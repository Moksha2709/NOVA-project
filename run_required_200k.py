"""
Required benchmark + modality analysis + 2D projections on the SAME 200k training sample as the hybrid models (S3-S6),
so every model in the project is trained on one size. Same val_bench (10k) / test_bench (20k).

Identical protocol to src/models.run_benchmark_suite (70k): 3-fold StratifiedGroupKFold CV with the feature extractor
fitted inside each fold, the same candidate grids per model, DT depth / pruning / structure sweeps, PCA explained
variance + PCA-vs-no-PCA logistic regression, validation-weighted soft voting, selection on validation only.

Parts (each checkpointed in results/required_200k/; re-running skips finished parts/models):
  A  required models                -> metrics.csv, validation_metrics.csv, tuning_details.json, confusion_matrices/, plots 08-10
  B  modality recovery + ablation   -> ablation_results.csv, plots 11, 15
  C  2D projections                 -> plot 14
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe, save_model_artifacts
from src.extra_analysis import _eval_modality_fixed
from src.feature_engineering import PackagingFeatureExtractor
from src.models import _cv_macro_f1, _fit_and_eval_split, _prepare_cv_folds, _run_pca_explained_variance, _tune_decision_tree_cv
from src.preprocessing import _sample_by_groups
from src.visualization import plot_confusion_matrix, plot_model_benchmark

SEED = 2026
PD = Path("data/processed")
OUT = Path("results/required_200k")
PLOTS = OUT / "plots"
CM = OUT / "confusion_matrices"
CKPT = OUT / "ckpt"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    for d in (OUT, PLOTS, CM, CKPT):
        d.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    log("Loading 200k group sample (same as run_v2_200k.py), val_bench, test_bench...")
    train_raw = _sample_by_groups(pd.read_parquet(PD / "train_full.parquet"), 200_000, seed=SEED)
    val_raw = pd.read_parquet(PD / "val_bench.parquet")
    test_raw = pd.read_parquet(PD / "test_bench.parquet")
    assert not set(train_raw["split_group_id"]) & set(test_raw["split_group_id"])
    assert not set(train_raw["split_group_id"]) & set(val_raw["split_group_id"])
    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_raw["nova_group"].to_numpy(dtype=np.int64)
    log(f"train={len(train_raw):,} val={len(val_raw):,} test={len(test_raw):,}")

    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=True)
    X_train = ext.fit_transform(train_raw).to_numpy(dtype=np.float32)
    X_val = ext.transform(val_raw).to_numpy(dtype=np.float32)
    X_test = ext.transform(test_raw).to_numpy(dtype=np.float32)
    log(f"raw_text_packaging features: {X_train.shape[1]}")

    tuning_path = OUT / "tuning_details.json"
    tuning: dict[str, Any] = json.loads(tuning_path.read_text()) if tuning_path.exists() else {}

    def save_tuning() -> None:
        tuning_path.write_text(json.dumps(tuning, indent=2, default=str), encoding="utf-8")

    val_results: list[dict] = []
    test_results: list[dict] = []
    probas: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def done(name: str) -> Path:
        return CKPT / (name.replace(" ", "_").replace("(", "").replace(")", "").replace("%", "pct").replace("+", "plus") + ".npz")

    def record(name, yvp, yvpr, ytp, ytpr, tr_t, vi, ti) -> None:
        rv = evaluate_predictions(name, y_val, yvp, yvpr, tr_t, vi, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
        rt = evaluate_predictions(name, y_test, ytp, ytpr, tr_t, ti, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
        val_results.append(rv)
        test_results.append(rt)
        probas[name] = (yvpr, ytpr)
        save_model_artifacts(rt, CM, classes=NOVA_CLASSES)
        np.savez(done(name), yvp=yvp, yvpr=yvpr, ytp=ytp, ytpr=ytpr, t=np.array([tr_t, vi, ti]))
        results_to_dataframe(val_results).to_csv(OUT / "validation_metrics.csv", index=False)
        results_to_dataframe(test_results).to_csv(OUT / "metrics.csv", index=False)
        log(f"  {name:38s} Val MF1={rv['macro_f1']:.4f} | Test MF1={rt['macro_f1']:.4f} | Acc={rt['accuracy']:.4f} | train {tr_t:.1f}s")

    def resume(name: str) -> bool:
        if done(name).exists():
            z = np.load(done(name))
            record(name, z["yvp"], z["yvpr"], z["ytp"], z["ytpr"], *z["t"].tolist())
            return True
        return False

    folds = None

    def get_folds():
        nonlocal folds
        if folds is None:
            log("Building 3-fold StratifiedGroupKFold CV (extractor fitted inside each fold)...")
            folds = _prepare_cv_folds(train_raw, feature_mode="raw_text_packaging", n_splits=3, seed=SEED)
        return folds

    # ---------------------------------------------------------------- A. required models
    log("PART A: required benchmark")
    if not resume("Majority Baseline"):
        record("Majority Baseline", *_fit_and_eval_split(DummyClassifier(strategy="most_frequent"), X_train, y_train, X_val, X_test))

    if not resume("Decision Tree (Tuned)"):
        dt_params, dt_info = _tune_decision_tree_cv(get_folds(), PLOTS, seed=SEED)
        tuning["decision_tree"] = dt_info
        save_tuning()
        record("Decision Tree (Tuned)", *_fit_and_eval_split(DecisionTreeClassifier(**dt_params, random_state=SEED), X_train, y_train, X_val, X_test))

    def tune(key: str, cands: list[dict], make, **cv_kw) -> dict:
        if key in tuning:
            return tuning[key]["best_params"]
        best, best_sc = None, -1.0
        for cfg in cands:
            sc, _ = _cv_macro_f1(get_folds(), lambda cfg=cfg: make(cfg), **({k: (v(cfg) if callable(v) else v) for k, v in cv_kw.items()}))
            log(f"    {key} {cfg} -> CV {sc:.4f}")
            if sc > best_sc:
                best, best_sc = cfg, sc
        tuning[key] = {"best_params": best, "best_cv_macro_f1": best_sc}
        save_tuning()
        return best

    if not resume("Random Forest (Tuned)"):
        rf_c = list(ParameterSampler({"n_estimators": [150, 250], "max_depth": [20, 30, None], "max_features": ["sqrt", 0.2],
                                      "min_samples_split": [2, 10], "min_samples_leaf": [2, 5], "class_weight": [None, "balanced_subsample"]},
                                     n_iter=6, random_state=SEED))
        cfg = tune("random_forest", rf_c, lambda c: RandomForestClassifier(**c, random_state=SEED, n_jobs=-1))
        record("Random Forest (Tuned)", *_fit_and_eval_split(RandomForestClassifier(**cfg, random_state=SEED, n_jobs=-1), X_train, y_train, X_val, X_test))

    lr_pipe = lambda c, pca=False: Pipeline([("scaler", StandardScaler())] + ([("pca", PCA(n_components=0.95, svd_solver="full", random_state=SEED))] if pca else [])  # noqa: E731
                                            + [("clf", LogisticRegression(max_iter=600, random_state=SEED, **c))])
    if "pca_analysis" not in tuning:
        pca_info = _run_pca_explained_variance(X_train, PLOTS, seed=SEED)
        lr_cfg = tune("logreg", [{"C": 0.2, "class_weight": "balanced"}, {"C": 1.0, "class_weight": "balanced"}, {"C": 1.0, "class_weight": None}], lr_pipe)
        pca_sc, _ = _cv_macro_f1(get_folds(), lambda: lr_pipe(lr_cfg, pca=True))
        tuning["pca_analysis"] = {**pca_info, "lr_best_params": lr_cfg, "lr_no_pca_cv_macro_f1": tuning["logreg"]["best_cv_macro_f1"], "lr_with_pca_cv_macro_f1": pca_sc}
        save_tuning()
    lr_cfg = tuning["pca_analysis"]["lr_best_params"]
    if not resume("Logistic Regression (No PCA)"):
        record("Logistic Regression (No PCA)", *_fit_and_eval_split(lr_pipe(lr_cfg), X_train, y_train, X_val, X_test))
    if not resume("PCA (95% Var) + Logistic Regression"):
        record("PCA (95% Var) + Logistic Regression", *_fit_and_eval_split(lr_pipe(lr_cfg, pca=True), X_train, y_train, X_val, X_test))

    ada = lambda c: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=c["max_depth"], random_state=SEED),  # noqa: E731
                                       n_estimators=c["n_estimators"], learning_rate=c["learning_rate"], random_state=SEED)
    if not resume("AdaBoost"):
        cfg = tune("adaboost", [{"max_depth": 2, "n_estimators": 80, "learning_rate": 0.5}, {"max_depth": 3, "n_estimators": 140, "learning_rate": 0.5}], ada)
        record("AdaBoost", *_fit_and_eval_split(ada(cfg), X_train, y_train, X_val, X_test))

    gb = lambda c: GradientBoostingClassifier(**c, subsample=0.8, random_state=SEED)  # noqa: E731
    if not resume("Gradient Boosting (sklearn)"):
        cfg = tune("gradient_boosting_sklearn", [{"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "max_features": "sqrt"},
                                                 {"n_estimators": 120, "max_depth": 5, "learning_rate": 0.1, "max_features": 0.3}], gb)
        record("Gradient Boosting (sklearn)", *_fit_and_eval_split(gb(cfg), X_train, y_train, X_val, X_test))

    xgb = lambda c: XGBClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], learning_rate=c["learning_rate"],  # noqa: E731
                                  subsample=c["subsample"], colsample_bytree=c["colsample_bytree"], tree_method="hist",
                                  eval_metric="mlogloss", random_state=SEED, n_jobs=-1)
    if not resume("XGBoost"):
        cfg = tune("xgboost", [
            {"n_estimators": 400, "max_depth": 7, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "weight_mode": None},
            {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "weight_mode": "sqrt_balanced"},
            {"n_estimators": 400, "max_depth": 7, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "weight_mode": "balanced"}],
            xgb, zero_indexed=True, weight_mode=lambda c: c["weight_mode"])
        sw = None
        if cfg["weight_mode"] == "balanced":
            sw = compute_sample_weight("balanced", y_train - 1)
        elif cfg["weight_mode"] == "sqrt_balanced":
            sw = np.sqrt(compute_sample_weight("balanced", y_train - 1))
        record("XGBoost", *_fit_and_eval_split(xgb(cfg), X_train, y_train, X_val, X_test, zero_indexed=True, sample_weight=sw))

    lgbm = lambda c: LGBMClassifier(**c, random_state=SEED, n_jobs=-1, verbose=-1)  # noqa: E731
    lgbm_cands = [
        {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "class_weight": None},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9, "class_weight": None},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9, "class_weight": "balanced"}]
    if not resume("LightGBM"):
        cfg = tune("lightgbm", lgbm_cands, lgbm)
        record("LightGBM", *_fit_and_eval_split(lgbm(cfg), X_train, y_train, X_val, X_test))

    cb = lambda c: CatBoostClassifier(**c, loss_function="MultiClass", random_seed=SEED, thread_count=-1, verbose=0,  # noqa: E731
                                      train_dir=str(OUT / "catboost_info"))
    if not resume("CatBoost"):
        cfg = tune("catboost", [{"iterations": 600, "depth": 6, "learning_rate": 0.1, "auto_class_weights": None},
                                {"iterations": 700, "depth": 7, "learning_rate": 0.08, "auto_class_weights": "Balanced"}], cb)
        record("CatBoost", *_fit_and_eval_split(cb(cfg), X_train, y_train, X_val, X_test))

    ens = ["XGBoost", "LightGBM", "CatBoost", "Random Forest (Tuned)"]
    vs = np.stack([probas[m][0] for m in ens], axis=-1)
    ts = np.stack([probas[m][1] for m in ens], axis=-1)

    def neg_f1(w_raw):
        w = np.exp(w_raw) / np.exp(w_raw).sum()
        return -f1_score(y_val, np.tensordot(vs, w, axes=([-1], [0])).argmax(1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0)

    w_raw = minimize(neg_f1, np.zeros(len(ens)), method="Nelder-Mead", options={"maxiter": 300}).x
    w = np.exp(w_raw) / np.exp(w_raw).sum()
    tuning["ensemble"] = {"models": ens, "validation_optimal_weights": {m: round(float(x), 4) for m, x in zip(ens, w)}}
    save_tuning()
    pv, pt = np.tensordot(vs, w, axes=([-1], [0])), np.tensordot(ts, w, axes=([-1], [0]))
    trt = sum(r["train_time_sec"] for r in test_results if r["model"] in ens)
    vit = sum(r["inference_time_sec"] for r in val_results if r["model"] in ens)
    tit = sum(r["inference_time_sec"] for r in test_results if r["model"] in ens)
    if "Ensemble (Soft-Voting)" not in [r["model"] for r in test_results]:
        record("Ensemble (Soft-Voting)", pv.argmax(1) + 1, pv, pt.argmax(1) + 1, pt, trt, vit, tit)

    test_df = results_to_dataframe(test_results)
    plot_model_benchmark(test_df, PLOTS / "10_model_benchmark_comparison.png")
    for r in test_results:
        plot_confusion_matrix(r["confusion_matrix"], r["model"], CM / f"{r['model'].lower().replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus').replace('%', 'pct')}_cm.png")
    best_val = max(val_results, key=lambda r: r["macro_f1"])["model"]
    log(f"PART A done. Validation-selected: {best_val} (test {next(r['macro_f1'] for r in test_results if r['model'] == best_val):.4f})")

    # ---------------------------------------------------------------- B. modality recovery + ablation
    abl_path = OUT / "ablation_results.csv"
    if not abl_path.exists():
        log("PART B: modality recovery + ablation (fixed LightGBM config tuned at 200k)")
        lgbm_params = tuning["lightgbm"]["best_params"]
        specs = [
            ("E1: Nutrition Only (Raw)", ("nutrition",)), ("E2: Categories Only (OFF)", ("categories",)),
            ("E3: Ingredients Only (Raw Text)", ("ingredients",)), ("E4: Raw-Text Additive Rules Only", ("raw_text_additives",)),
            ("E5: OFF-Parsed Additives Only", ("additives",)), ("E6: Metadata Only", ("metadata",)),
            ("E7: Raw Ingredients + Raw Additive Rules", ("ingredients", "raw_text_additives")),
            ("E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)", ("nutrition", "ingredients", "raw_text_additives")),
            ("E9: Strict Packaging (+OFF additives_tags)", ("nutrition", "ingredients", "additives")),
            ("E10: Nutrition + Categories (No Text)", ("nutrition", "categories")),
            ("E11: Packaging + Categories + Countries", ("nutrition", "ingredients", "additives", "categories", "countries")),
            ("E12: All Features (Extended Metadata)", ("nutrition", "ingredients", "additives", "categories", "countries", "metadata")),
            ("Raw Ablation: Minus Ingredients", ("nutrition", "raw_text_additives")),
            ("Raw Ablation: Minus Raw Additive Rules", ("nutrition", "ingredients")),
            ("Raw Ablation: Minus Nutrition", ("ingredients", "raw_text_additives")),
        ]
        rows = []
        part = OUT / "ablation_partial.csv"
        if part.exists():
            rows = pd.read_csv(part).to_dict("records")
        for name, groups in specs:
            if any(r["experiment"] == name for r in rows):
                continue
            res = _eval_modality_fixed(name, groups, train_raw, y_train, test_raw, y_test, lgbm_params, seed=SEED)
            rows.append(res)
            pd.DataFrame(rows).to_csv(part, index=False)
            log(f"  {name:48s} macro F1 {res['macro_f1']:.4f} | NOVA4 R {res['nova4_recall']:.3f}")
        abl = pd.DataFrame(rows)
        abl.to_csv(abl_path, index=False)
        part.unlink(missing_ok=True)
        plot_ablation(abl)

    # ---------------------------------------------------------------- C. 2D projections
    if not (PLOTS / "14_2d_class_separation_pca_tsne.png").exists():
        log("PART C: 2D projections fitted on the 200k training features")
        plot_2d(X_train, y_train, X_test, y_test)
    log(f"ALL DONE in {(time.perf_counter() - t_all) / 60:.1f} min")


def plot_ablation(abl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    rec = abl[abl["experiment"].str.startswith("E")].sort_values("macro_f1")
    axes[0].barh(rec["experiment"], rec["macro_f1"], color="#2a9d8f")
    for i, v in enumerate(rec["macro_f1"]):
        axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("Test macro F1")
    axes[0].set_title("Information recovered per source (LightGBM, 200k training rows)", fontsize=11)
    full = float(abl.loc[abl["experiment"].str.startswith("E8"), "macro_f1"].iloc[0])
    a = abl[abl["experiment"].str.startswith("Raw Ablation")].copy()
    a["delta"] = a["macro_f1"] - full
    a = a.sort_values("delta")
    axes[1].barh(a["experiment"], a["delta"], color="#e76f51")
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_xlim(a["delta"].min() * 1.32, 0.02)
    for i, v in enumerate(a["delta"]):
        axes[1].text(v - 0.005, i, f"{v:+.4f}", va="center", ha="right", fontsize=8.5)
    axes[1].set_xlabel("Change in macro F1 vs raw-text packaging model")
    axes[1].set_title(f"Leave-one-group-out ablation (full = {full:.4f})", fontsize=11)
    plt.tight_layout()
    plt.savefig(PLOTS / "11_information_recovery_and_ablation.png", dpi=200)
    plt.close(fig)

    n4 = abl[abl["experiment"].str.startswith("E")].sort_values("nova4_f1")
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    yp = np.arange(len(n4))
    ax.barh(yp - 0.18, n4["nova4_precision"], height=0.35, label="NOVA 4 precision", color="#457b9d")
    ax.barh(yp + 0.18, n4["nova4_recall"], height=0.35, label="NOVA 4 recall", color="#e76f51")
    ax.plot(n4["nova4_f1"], yp, "o-", color="#1d3557", label="NOVA 4 F1", linewidth=2)
    ax.set_yticks(yp)
    ax.set_yticklabels(n4["experiment"])
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("Score")
    ax.set_title("Recovery of ultra-processed (NOVA 4) products per information source (200k)", fontsize=11)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS / "15_nova4_recovery_by_modality.png", dpi=200)
    plt.close(fig)


def plot_2d(X_train, y_train, X_test, y_test) -> None:
    rng = np.random.default_rng(SEED)
    sc = StandardScaler().fit(X_train)
    Xs = sc.transform(X_train)
    pca2 = PCA(n_components=2, random_state=SEED).fit(Xs)
    pca50 = PCA(n_components=50, random_state=SEED).fit(Xs)
    lda = LinearDiscriminantAnalysis(n_components=2).fit(Xs, y_train)
    idx = np.concatenate([rng.choice(np.where(y_test == c)[0], size=min(1000, int((y_test == c).sum())), replace=False) for c in NOVA_CLASSES])
    Xv = sc.transform(X_test[idx])
    Zp, Zl = pca2.transform(Xv), lda.transform(Xv)
    Zt = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=SEED).fit_transform(pca50.transform(Xv))
    yv = y_test[idx]
    pal = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600"}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for c in NOVA_CLASSES:
        m = yv == c
        for ax, Z in zip(axes, (Zp, Zl, Zt)):
            ax.scatter(Z[m, 0], Z[m, 1], s=9, alpha=0.5, color=pal[c], label=f"NOVA {c}")
    titles = [f"PCA fitted on 200k train (variance kept {pca2.explained_variance_ratio_.sum() * 100:.1f}%)",
              "LDA fitted on 200k train (supervised)", "t-SNE of 4,000 test products (exploratory)"]
    for ax, t, (xl, yl) in zip(axes, titles, (("PC 1", "PC 2"), ("LD 1", "LD 2"), ("t-SNE 1", "t-SNE 2"))):
        ax.set_title(t, fontsize=10.5)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS / "14_2d_class_separation_pca_tsne.png", dpi=200)
    plt.close(fig)
    json.dump({"pca_2d_variance_pct": round(float(pca2.explained_variance_ratio_.sum() * 100), 2)},
              open(OUT / "projection_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
