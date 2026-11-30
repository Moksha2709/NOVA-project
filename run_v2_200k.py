"""
Scale-up experiment: re-train the validated V2 hybrid pipeline on a larger
group-preserving sample of train_full (default 200k rows) and evaluate on the
SAME val_bench (10k) / test_bench (20k) used by run_v2_experiments.py, so the
result is directly comparable with the 70k benchmark.

Protocol (no test-set selection):
  - Configuration (text model, missing strategy, GBDT params) is fixed to what
    run_v2_experiments.py selected on validation (hyperparameters_bench.json).
  - Blend weights are fitted on val_bench; class multipliers via 5-fold CV on val_bench.
  - The final model is chosen by validation Macro F1 only.

Usage:
    python run_v2_200k.py                 # 200,000 training rows
    python run_v2_200k.py --train-size 150000

Outputs go to results/v2_<N>k/ (nothing in results/v2_experiments is overwritten).
"""
from __future__ import annotations

import argparse
import gc
import shutil
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from run_v2_experiments import fit_predict_mlp
from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe, save_model_artifacts
from src.hybrid_pipeline import (
    EnhancedStructuredExtractor,
    SparseTextFeatureBuilder,
    TextPlusTagsBuilder,
    apply_class_multipliers,
    optimize_class_multipliers,
)
from src.preprocessing import _sample_by_groups
from src.visualization import plot_confusion_matrix

PROCESSED_DIR = Path("data/processed")
BENCH_HP = Path("results/v2_experiments/hyperparameters_bench.json")
SEED = 2026


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_text_clf(c_kw: dict[str, Any]) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(LinearSVC(random_state=SEED, **c_kw), cv=3, method="sigmoid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-size", type=int, default=200_000)
    ap.add_argument("--feature-mode", default="raw_text_packaging",
                    choices=["raw_text_packaging", "strict_packaging", "packaging_plus_category", "extended_metadata"])
    ap.add_argument("--text-tags", action="store_true", help="add category/country tag bag to the text branch")
    ap.add_argument("--reuse-text-ckpt", default="", help="path to a text-branch checkpoint to reuse (same sample + text config)")
    args = ap.parse_args()

    suffix = "" if args.feature_mode == "raw_text_packaging" else f"_{args.feature_mode}"
    suffix += "_texttags" if args.text_tags else ""
    out_dir = Path(f"results/v2_{args.train_size // 1000}k{suffix}")
    (out_dir / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    ckpt_text = out_dir / "ckpt_text_branch.npz"
    if args.reuse_text_ckpt and not ckpt_text.exists():
        # the checkpoint's text model must match: a text+tags run can only reuse a text+tags checkpoint and vice versa
        assert args.text_tags == ("texttags" in str(args.reuse_text_ckpt)), "text-model checkpoint does not match --text-tags"
        shutil.copy(args.reuse_text_ckpt, ckpt_text)
    t_all = time.perf_counter()
    log(f"feature_mode={args.feature_mode} | text_tags={args.text_tags} | out={out_dir}")
    REGIME = args.feature_mode + ("+text_tags" if args.text_tags else "")
    TextBuilder = TextPlusTagsBuilder if args.text_tags else SparseTextFeatureBuilder

    hp = json.loads(BENCH_HP.read_text(encoding="utf-8"))
    miss_strat = hp["missing_strategy"]
    b_kw = hp["branch_a_text"]["builder"]
    c_kw = hp["branch_a_text"]["clf_params"]
    assert hp["branch_a_text"]["clf_type"] == "svc", "script assumes the val-selected Calibrated LinearSVC text model"
    lgbm_params = hp["branch_b_lgbm"]
    xgb_params = hp["branch_b_xgb"]
    cb_params = hp["branch_b_catboost"]

    # ------------------------------------------------------------------ data
    log(f"Loading train_full and sampling {args.train_size:,} rows (group-preserving, class-stratified)...")
    train_full = pd.read_parquet(PROCESSED_DIR / "train_full.parquet")
    train_raw = _sample_by_groups(train_full, args.train_size, seed=SEED)
    del train_full
    gc.collect()
    val_raw = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet")
    test_raw = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet")

    # Leakage guard: no shared groups / barcodes between train and val/test
    tr_groups = set(train_raw["split_group_id"])
    assert not tr_groups & set(val_raw["split_group_id"]), "train/val group overlap!"
    assert not tr_groups & set(test_raw["split_group_id"]), "train/test group overlap!"
    if "code" in train_raw.columns:
        tr_codes = set(train_raw["code"])
        assert not tr_codes & set(test_raw["code"]), "train/test barcode overlap!"

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_raw["nova_group"].to_numpy(dtype=np.int64)
    groups_train = train_raw["split_group_id"].to_numpy()
    log(f"train={len(train_raw):,} | val={len(val_raw):,} | test={len(test_raw):,} | "
        f"train class counts={dict(zip(*np.unique(y_train, return_counts=True)))}")

    val_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []
    P_val: dict[str, np.ndarray] = {}
    P_test: dict[str, np.ndarray] = {}
    train_t: dict[str, float] = {}
    infer_t: dict[str, float] = {}  # test-set inference time

    def record(name: str, pv: np.ndarray, pt: np.ndarray, tr_s: float, inf_s: float) -> None:
        rv = evaluate_predictions(name, y_val, pv.argmax(axis=1) + 1, pv, tr_s, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
        rt = evaluate_predictions(name, y_test, pt.argmax(axis=1) + 1, pt, tr_s, inf_s, classes=NOVA_CLASSES, feature_regime=REGIME)
        val_records.append(rv)
        test_records.append(rt)
        log(f"   {name:42s} Val MF1={rv['macro_f1']:.4f} | Test MF1={rt['macro_f1']:.4f} | Acc={rt['accuracy']:.4f} | train {tr_s:.0f}s")

    # ------------------------------------------------------------------ Branch A text (+ OOF), checkpointed
    if ckpt_text.exists():
        log(f"Loading text-branch checkpoint {ckpt_text}")
        z = np.load(ckpt_text)
        text_oof, p_text_val, p_text_test = z["oof"], z["val"], z["test"]
        train_t["text"], infer_t["text"] = float(z["train_t"]), float(z["infer_t"])
        assert len(text_oof) == len(y_train), "checkpoint was made with a different train sample"
    else:
        log("Branch A: fitting word+char TF-IDF + Calibrated LinearSVC on full train sample...")
        t0 = time.perf_counter()
        tb = TextBuilder(**b_kw).fit(train_raw)
        Xs_tr = tb.transform(train_raw)
        clf = make_text_clf(c_kw).fit(Xs_tr, y_train)
        train_t["text"] = time.perf_counter() - t0
        del Xs_tr
        p_text_val = clf.predict_proba(tb.transform(val_raw)).astype(np.float32)
        t1 = time.perf_counter()
        p_text_test = clf.predict_proba(tb.transform(test_raw)).astype(np.float32)
        infer_t["text"] = time.perf_counter() - t1
        del tb, clf
        gc.collect()
        log(f"   text model trained in {train_t['text']:.0f}s")

        log("Branch A: 5-fold StratifiedGroupKFold out-of-fold probabilities (leak-free stacking input)...")
        text_oof = np.zeros((len(y_train), 4), dtype=np.float32)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for fi, (tr_idx, va_idx) in enumerate(sgkf.split(train_raw, y_train, groups_train)):
            tf0 = time.perf_counter()
            tb_f = TextBuilder(**b_kw).fit(train_raw.iloc[tr_idx])
            c_f = make_text_clf(c_kw).fit(tb_f.transform(train_raw.iloc[tr_idx]), y_train[tr_idx])
            text_oof[va_idx] = c_f.predict_proba(tb_f.transform(train_raw.iloc[va_idx])).astype(np.float32)
            del tb_f, c_f
            gc.collect()
            log(f"   OOF fold {fi + 1}/5 done ({time.perf_counter() - tf0:.0f}s)")
        np.savez_compressed(ckpt_text, oof=text_oof, val=p_text_val, test=p_text_test,
                            train_t=train_t["text"], infer_t=infer_t["text"])
        log(f"   checkpoint saved -> {ckpt_text}")

    record("Branch A Text (Word+Char Calibrated LinearSVC)",p_text_val, p_text_test, train_t["text"], infer_t["text"])
    P_val["text"], P_test["text"] = p_text_val, p_text_test

    # ------------------------------------------------------------------ Branch B structured features
    log("Extracting enhanced structured features (SVD48)...")
    t0 = time.perf_counter()
    ext = EnhancedStructuredExtractor(feature_mode=args.feature_mode, missing_strategy=miss_strat, svd_components=48, seed=SEED)
    X_tr_s = ext.fit_transform(train_raw)
    X_va_s = ext.transform(val_raw)
    X_te_s = ext.transform(test_raw)
    feat_t = time.perf_counter() - t0
    log(f"   structured shape {X_tr_s.shape} ({feat_t:.0f}s)")

    X_tr = np.hstack([X_tr_s, text_oof]).astype(np.float32)
    X_va = np.hstack([X_va_s, p_text_val]).astype(np.float32)
    X_te = np.hstack([X_te_s, p_text_test]).astype(np.float32)

    def fit_eval(key: str, name: str, model: Any, y_fit: np.ndarray) -> None:
        log(f"Training {name}...")
        t0 = time.perf_counter()
        model.fit(X_tr, y_fit)
        train_t[key] = time.perf_counter() - t0
        pv = model.predict_proba(X_va)
        t1 = time.perf_counter()
        pt = model.predict_proba(X_te)
        infer_t[key] = time.perf_counter() - t1
        P_val[key], P_test[key] = pv, pt
        record(name, pv, pt, train_t[key], infer_t[key])

    fit_eval("lgbm", "Text-Informed LightGBM", LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=-1, verbose=-1), y_train)
    fit_eval("xgb", "Text-Informed XGBoost",
             XGBClassifier(**xgb_params, tree_method="hist", eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0), y_train - 1)
    fit_eval("cb", "Text-Informed CatBoost",
             CatBoostClassifier(**cb_params, loss_function="MultiClass", random_seed=SEED, thread_count=-1, verbose=0,
                                train_dir=str(out_dir / "catboost_info")), y_train)

    log("Training Text-Informed PyTorch MLP...")
    pv, pt, tr_s, inf_s = fit_predict_mlp(X_tr, y_train, X_va, y_val, X_te, seed=SEED)
    train_t["mlp"], infer_t["mlp"] = tr_s, inf_s
    P_val["mlp"], P_test["mlp"] = pv, pt
    record("Text-Informed PyTorch MLP", pv, pt, tr_s, inf_s)

    # ------------------------------------------------------------------ 5-model blend (weights fitted on val only)
    comps = ["text", "lgbm", "xgb", "cb", "mlp"]
    v_stack = np.stack([P_val[k] for k in comps], axis=-1)
    t_stack = np.stack([P_test[k] for k in comps], axis=-1)

    def neg_f1(w_raw: np.ndarray) -> float:
        w = np.exp(w_raw) / np.exp(w_raw).sum()
        return -f1_score(y_val, np.tensordot(v_stack, w, axes=([-1], [0])).argmax(axis=1) + 1,
                         labels=NOVA_CLASSES, average="macro", zero_division=0)

    w_raw = minimize(neg_f1, np.zeros(len(comps)), method="Nelder-Mead", options={"maxiter": 400}).x
    w = np.exp(w_raw) / np.exp(w_raw).sum()
    p_blend_val = np.tensordot(v_stack, w, axes=([-1], [0]))
    t1 = time.perf_counter()
    p_blend_test = np.tensordot(t_stack, w, axes=([-1], [0]))
    blend_overhead = time.perf_counter() - t1
    blend_train = sum(train_t.values()) + feat_t
    # Blend inference = all component inferences + structured feature extraction share + combination
    blend_infer = sum(infer_t[k] for k in comps) + blend_overhead
    record("Hybrid 5-Model Blend", p_blend_val, p_blend_test, blend_train, blend_infer)

    # Class multipliers: 5-fold group CV inside val_bench (test never touched)
    log("Optimising class multipliers via 5-fold CV on val_bench...")
    sgkf_v = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_adj = np.zeros_like(y_val)
    mults = []
    for tr_v, va_v in sgkf_v.split(p_blend_val, y_val, val_raw["split_group_id"].to_numpy()):
        m = optimize_class_multipliers(y_val[tr_v], p_blend_val[tr_v], bounds=(0.70, 1.45))
        mults.append(m)
        oof_adj[va_v] = apply_class_multipliers(p_blend_val[va_v], m)
    mult = np.mean(mults, axis=0)
    adj_test = apply_class_multipliers(p_blend_test, mult)
    rv = evaluate_predictions("Hybrid 5-Model Blend + ClassMultipliers", y_val, oof_adj, p_blend_val, blend_train, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt = evaluate_predictions("Hybrid 5-Model Blend + ClassMultipliers", y_test, adj_test, p_blend_test, blend_train, blend_infer, classes=NOVA_CLASSES, feature_regime=REGIME)
    val_records.append(rv)
    test_records.append(rt)
    log(f"   {'Hybrid 5-Model Blend + ClassMultipliers':42s} Val MF1={rv['macro_f1']:.4f} | Test MF1={rt['macro_f1']:.4f} | Acc={rt['accuracy']:.4f}")

    # ------------------------------------------------------------------ save
    val_df = results_to_dataframe(val_records)
    test_df = results_to_dataframe(test_records)
    val_df.to_csv(out_dir / "val_results.csv", index=False)
    test_df.to_csv(out_dir / "test_results.csv", index=False)

    best_val_name = max(val_records, key=lambda r: r["macro_f1"])["model"]
    best_rt = next(r for r in test_records if r["model"] == best_val_name)
    for r in test_records:
        save_model_artifacts(r, out_dir / "confusion_matrices", classes=NOVA_CLASSES)
    plot_confusion_matrix(best_rt["confusion_matrix"], best_val_name, out_dir / "confusion_matrices" / "best_model_cm.png")

    np.savez_compressed(out_dir / "test_predictions_and_probas.npz", y_test=y_test, y_val=y_val,
                        p_blend_test=p_blend_test, p_blend_val=p_blend_val, pred_adj_test=adj_test,
                        **{f"p_{k}_test": P_test[k] for k in comps})

    summary = {
        "feature_mode": args.feature_mode, "text_tags": bool(args.text_tags),
        "train_rows": int(len(train_raw)), "val_rows": int(len(val_raw)), "test_rows": int(len(test_raw)),
        "config_source": str(BENCH_HP),
        "blend_weights": {k: round(float(x), 4) for k, x in zip(comps, w)},
        "class_multipliers_cv_mean": [round(float(x), 4) for x in mult],
        "selected_by_validation": best_val_name,
        "selected_val_macro_f1": round(float(max(r["macro_f1"] for r in val_records)), 5),
        "selected_test_macro_f1": round(float(best_rt["macro_f1"]), 5),
        "selected_test_accuracy": round(float(best_rt["accuracy"]), 5),
        "reference_70k_val_selected_test_macro_f1": 0.93266,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log("=" * 70)
    log(f"Selected by VALIDATION: {best_val_name}")
    log(f"  Test Macro F1 = {best_rt['macro_f1']:.4f} (70k reference: 0.9327) | Test Acc = {best_rt['accuracy']:.4f}")
    log(f"Total runtime {summary['total_runtime_sec'] / 60:.1f} min | results in {out_dir}")


if __name__ == "__main__":
    main()
