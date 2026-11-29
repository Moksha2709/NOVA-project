"""
Fast-track Stage 5b: Cleanlab + Stacking with Optuna-best params
Skips re-running Optuna -- uses the confirmed best params from prior runs.

Baseline: XGBoost on raw_text_packaging  Test Macro F1 = 0.9036

NOTE: The if __name__ == '__main__' guard is REQUIRED on Windows to prevent
      multiprocessing spawn from re-importing this module as a child process.
"""
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.improvements import run_cleanlab_cleaning
from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe
from src.feature_engineering import PackagingFeatureExtractor

# ── Paths ──────────────────────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR   = Path("results")
IMP_DIR       = RESULTS_DIR / "improvements"

SEED = 2026

# ── Best params from completed Optuna runs ─────────────────────────────────────
XGB_BEST = {
    "n_estimators":    403,
    "max_depth":       9,
    "learning_rate":   0.11540061424164137,
    "subsample":       0.7991364646447663,
    "colsample_bytree":0.8730865776312007,
    "reg_alpha":       0.01678313038219111,
    "reg_lambda":      0.34304709687412294,
    "min_child_weight":7,
    "gamma":           0.3193138502288908,
}
LGBM_BEST = {
    "n_estimators":     350,
    "num_leaves":       127,
    "learning_rate":    0.09,
    "subsample":        0.85,
    "colsample_bytree": 0.90,
    "reg_alpha":        0.05,
    "reg_lambda":       0.50,
    "min_child_samples":20,
}


def main():
    IMP_DIR.mkdir(parents=True, exist_ok=True)
    (IMP_DIR / "confusion_matrices").mkdir(exist_ok=True)

    print("=" * 60)
    print("STAGE 5b FAST-TRACK: Cleanlab + Optuna-best + Stacking")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────────
    print("\n[1/5] Loading data...")
    train_raw = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")
    val_raw   = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet")
    test_raw  = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet")

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val   = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test  = test_raw["nova_group"].to_numpy(dtype=np.int64)
    print(f"  train={len(y_train):,}  val={len(y_val):,}  test={len(y_test):,}")

    # ── Feature extraction ─────────────────────────────────────────────────────
    print("\n[2/5] Extracting features (raw_text_packaging)...")
    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=False)
    X_train = ext.fit_transform(train_raw).astype(np.float32)
    X_val   = ext.transform(val_raw).astype(np.float32)
    X_test  = ext.transform(test_raw).astype(np.float32)
    print(f"  X_train shape: {X_train.shape}")

    # ── Step 1: Cleanlab ───────────────────────────────────────────────────────
    print("\n[3/5] Running Cleanlab noisy-label detection...")
    t0 = time.perf_counter()
    X_clean, y_clean, cl_summary = run_cleanlab_cleaning(X_train, y_train, seed=SEED)
    cl_time = time.perf_counter() - t0
    print(f"  Cleanlab done in {cl_time/60:.1f} min")
    print(f"  Noisy labels removed: {cl_summary.get('issues_flagged', cl_summary.get('n_issues', 'N/A'))}")
    print(f"  Clean training set:   {len(y_clean):,} samples")

    with open(IMP_DIR / "cleanlab_summary.json", "w") as f:
        json.dump({k: int(v) if isinstance(v, np.integer) else v
                   for k, v in cl_summary.items()}, f, indent=2)

    # ── Step 2: Train individual models ───────────────────────────────────────
    print("\n[4/5] Training models with Optuna-best params on clean data...")

    # XGBoost
    print("  → XGBoost (Optuna-best)...")
    t0 = time.perf_counter()
    xgb = XGBClassifier(
        **XGB_BEST, tree_method="hist", eval_metric="mlogloss",
        random_state=SEED, n_jobs=-1, verbosity=0
    )
    xgb.fit(X_clean, y_clean - 1)
    xgb_tr_time = time.perf_counter() - t0
    print(f"     trained in {xgb_tr_time:.1f}s")

    xgb_val_p  = xgb.predict(X_val)  + 1
    xgb_val_pr = xgb.predict_proba(X_val)
    xgb_test_p = xgb.predict(X_test) + 1
    xgb_test_pr= xgb.predict_proba(X_test)

    rv_xgb = evaluate_predictions(
        "XGBoost (Optuna+Cleanlab)", y_val, xgb_val_p, xgb_val_pr,
        xgb_tr_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val"
    )
    rt_xgb = evaluate_predictions(
        "XGBoost (Optuna+Cleanlab)", y_test, xgb_test_p, xgb_test_pr,
        xgb_tr_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging"
    )
    print(f"     Val  Macro F1 = {rv_xgb['macro_f1']:.4f}")
    print(f"     Test Macro F1 = {rt_xgb['macro_f1']:.4f}")

    # LightGBM
    print("  → LightGBM (known-good params)...")
    t0 = time.perf_counter()
    lgbm = LGBMClassifier(**LGBM_BEST, random_state=SEED, n_jobs=1, verbose=-1)
    lgbm.fit(X_clean, y_clean)
    lgbm_tr_time = time.perf_counter() - t0
    print(f"     trained in {lgbm_tr_time:.1f}s")

    lgbm_val_p  = lgbm.predict(X_val).astype(int)
    lgbm_val_pr = lgbm.predict_proba(X_val)
    lgbm_test_p = lgbm.predict(X_test).astype(int)
    lgbm_test_pr= lgbm.predict_proba(X_test)

    rv_lgbm = evaluate_predictions(
        "LightGBM (Optuna+Cleanlab)", y_val, lgbm_val_p, lgbm_val_pr,
        lgbm_tr_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val"
    )
    rt_lgbm = evaluate_predictions(
        "LightGBM (Optuna+Cleanlab)", y_test, lgbm_test_p, lgbm_test_pr,
        lgbm_tr_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging"
    )
    print(f"     Val  Macro F1 = {rv_lgbm['macro_f1']:.4f}")
    print(f"     Test Macro F1 = {rt_lgbm['macro_f1']:.4f}")

    # ── Step 3: Stacked Generalisation ────────────────────────────────────────
    print("\n[5/5] Building stacked ensemble (5-fold OOF)...")
    n_samples = len(y_clean)
    n_cls     = 4
    xgb_oof   = np.zeros((n_samples, n_cls), dtype=np.float32)
    lgbm_oof  = np.zeros((n_samples, n_cls), dtype=np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_clean, y_clean)):
        t_fold = time.perf_counter()
        print(f"  Fold {fold_i+1}/5 ...", end=" ", flush=True)

        xf = XGBClassifier(
            **XGB_BEST, tree_method="hist", eval_metric="mlogloss",
            random_state=SEED, n_jobs=-1, verbosity=0
        )
        xf.fit(X_clean[tr_idx], y_clean[tr_idx] - 1)
        xgb_oof[va_idx] = xf.predict_proba(X_clean[va_idx])

        lf = LGBMClassifier(**LGBM_BEST, random_state=SEED, n_jobs=1, verbose=-1)
        lf.fit(X_clean[tr_idx], y_clean[tr_idx])
        lgbm_oof[va_idx] = lf.predict_proba(X_clean[va_idx])

        print(f"done ({time.perf_counter()-t_fold:.0f}s)")

    meta_X_tr = np.hstack([xgb_oof,    lgbm_oof])
    meta_X_va = np.hstack([xgb_val_pr, lgbm_val_pr])
    meta_X_te = np.hstack([xgb_test_pr,lgbm_test_pr])

    print("  Selecting meta-learner C on validation set...")
    best_C, best_vf1 = 1.0, -1.0
    for C in [0.01, 0.1, 0.5, 1.0, 5.0]:
        sc  = StandardScaler()
        mtr = sc.fit_transform(meta_X_tr)
        mva = sc.transform(meta_X_va)
        lr  = LogisticRegression(C=C, max_iter=400, random_state=SEED)
        lr.fit(mtr, y_clean)
        vf1 = f1_score(y_val, lr.predict(mva), labels=NOVA_CLASSES, average="macro", zero_division=0)
        print(f"    C={C:.2f}  Val F1={vf1:.4f}")
        if vf1 > best_vf1:
            best_C, best_vf1 = C, vf1

    print(f"  Best C={best_C}  Val F1={best_vf1:.4f}")

    sc_final     = StandardScaler()
    meta_X_tr_sc = sc_final.fit_transform(meta_X_tr)
    lr_final     = LogisticRegression(C=best_C, max_iter=400, random_state=SEED)
    lr_final.fit(meta_X_tr_sc, y_clean)

    st_val_p  = lr_final.predict(sc_final.transform(meta_X_va))
    st_val_pr = lr_final.predict_proba(sc_final.transform(meta_X_va))
    st_test_p = lr_final.predict(sc_final.transform(meta_X_te))
    st_test_pr= lr_final.predict_proba(sc_final.transform(meta_X_te))

    rv_st = evaluate_predictions(
        "Stacked Ensemble", y_val, st_val_p, st_val_pr,
        0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val"
    )
    rt_st = evaluate_predictions(
        "Stacked Ensemble", y_test, st_test_p, st_test_pr,
        0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging"
    )
    print(f"  Stacked Val  Macro F1 = {rv_st['macro_f1']:.4f}")
    print(f"  Stacked Test Macro F1 = {rt_st['macro_f1']:.4f}")

    # ── Save results ───────────────────────────────────────────────────────────
    val_df  = results_to_dataframe([rv_xgb, rv_lgbm, rv_st])
    test_df = results_to_dataframe([rt_xgb, rt_lgbm, rt_st])
    val_df.to_csv(IMP_DIR  / "improvements_val_metrics.csv",  index=False)
    test_df.to_csv(IMP_DIR / "improvements_test_metrics.csv", index=False)
    print(f"\nResults saved to {IMP_DIR}/")

    BASELINE = 0.9036
    print("\n" + "=" * 60)
    print("FINAL RESULTS vs BASELINE (Test Macro F1 = 0.9036)")
    print("=" * 60)
    for name, rt in [
        ("XGBoost (Optuna+Cleanlab)", rt_xgb),
        ("LightGBM (Optuna+Cleanlab)", rt_lgbm),
        ("Stacked Ensemble",          rt_st),
    ]:
        delta = rt["macro_f1"] - BASELINE
        print(f"  {name:35s}  {rt['macro_f1']:.4f}  ({delta:+.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
