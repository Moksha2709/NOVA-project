"""
Phase 8: Learning Curves (10k -> 754k) + Full-Scale 1.08M Hybrid Pipeline Verification.

Evaluates:
  1. Group-preserving Learning Curves [10k, 25k, 70k, 150k, 300k, 754k] on val_full (107,726 rows)
     for Branch A (Sparse Word+Char LinearSVC), Branch B (Enhanced Struct LightGBM), and Hybrid Soft-Vote.
  2. Full-Scale (754,073 train / 107,726 val / 215,450 untouched test):
     - raw_text_packaging: Branch A Text, Branch B Struct LGBM, Hybrid Soft-Vote,
       Text-Informed LightGBM, Text-Informed XGBoost, and Hybrid 3-Model Blend (Text+LGBM+XGB)
     - strict_packaging: Text-Informed LightGBM
     - extended_metadata: Text-Informed LightGBM
  3. Generates Plot 18 (18_learning_curves_scale.png) and saves full metrics + confusion matrices.
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe, save_model_artifacts
from src.hybrid_pipeline import EnhancedStructuredExtractor, SparseTextFeatureBuilder
from src.preprocessing import _sample_by_groups
from src.visualization import plot_confusion_matrix

sns.set_theme(style="whitegrid", context="notebook")

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
V2_DIR = RESULTS_DIR / "v2_experiments"
PLOTS_DIR = RESULTS_DIR / "plots"
SEED = 2026


def _get_peak_rss_mb() -> float:
    """Zero-overhead Windows OS process peak working set (RSS) in MB."""
    try:
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    (V2_DIR / "confusion_matrices").mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 8: LEARNING CURVES & FULL-SCALE 1.08M HYBRID VERIFICATION")
    print("=" * 72, flush=True)

    train_full = pd.read_parquet(PROCESSED_DIR / "train_full.parquet")
    val_full = pd.read_parquet(PROCESSED_DIR / "val_full.parquet")
    test_full = pd.read_parquet(PROCESSED_DIR / "test_full.parquet")

    y_train_f = train_full["nova_group"].to_numpy(dtype=np.int64)
    y_val_f = val_full["nova_group"].to_numpy(dtype=np.int64)
    y_test_f = test_full["nova_group"].to_numpy(dtype=np.int64)
    print(f"Loaded Full Splits: train={len(train_full):,} | val={len(val_full):,} | test={len(test_full):,}", flush=True)

    # ------------------------------------------------------------------
    # PART 1: Learning Curves (10k -> 754k) evaluated on val_full (107.7k)
    # ------------------------------------------------------------------
    print("\n[PART 1] Running Group-Preserving Learning Curves (evaluated on val_full)...", flush=True)
    lc_sizes = [10_000, 25_000, 70_000, 150_000, 300_000, len(train_full)]
    lc_rows = []

    lgbm_lc_cfg = dict(n_estimators=400, num_leaves=127, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=0.5, min_child_samples=20, random_state=SEED, n_jobs=12, verbose=-1)

    # Keep full-scale Branch A & B objects when n == len(train_full) so we don't duplicate work!
    full_tb = None
    full_clf_text = None
    full_p_text_val = None
    full_p_text_test = None
    full_text_tr_t = 0.0
    full_text_inf_t = 0.0
    full_struct_ext = None
    full_X_tr_struct = None
    full_X_va_struct = None
    full_X_te_struct = None
    full_lgbm_b = None
    full_p_lgbm_b_val = None
    full_p_lgbm_b_test = None
    full_lgbm_b_tr_t = 0.0
    full_lgbm_b_inf_t = 0.0

    for n_sz in lc_sizes:
        sub_df = train_full if n_sz >= len(train_full) else _sample_by_groups(train_full, n_sz, seed=SEED)
        y_sub = sub_df["nova_group"].to_numpy(dtype=np.int64)
        actual_n = len(sub_df)

        t_start = time.perf_counter()

        # Branch A: Sparse Word50k + Char50k Calibrated LinearSVC (consistent vocab across scale)
        print(f"  [LC N={actual_n:,}] Extracting sparse text & fitting LinearSVC...", flush=True)
        tb = SparseTextFeatureBuilder(word_max_features=50_000, char_max_features=50_000).fit(sub_df)
        Xs_tr = tb.transform(sub_df)
        Xs_va = tb.transform(val_full)
        t0 = time.perf_counter()
        clf_txt = CalibratedClassifierCV(LinearSVC(C=0.5, tol=1e-3, random_state=SEED), cv=2 if actual_n >= 300_000 else 3, method="sigmoid")
        clf_txt.fit(Xs_tr, y_sub)
        txt_tr_t = time.perf_counter() - t0
        p_txt_va = clf_txt.predict_proba(Xs_va)

        # Branch B: Enhanced Structured LightGBM
        print(f"  [LC N={actual_n:,}] Extracting structured features & fitting LightGBM...", flush=True)
        ex = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", missing_strategy="native_nan_all_flags", svd_components=48, seed=SEED)
        Xt_tr = ex.fit_transform(sub_df)
        Xt_va = ex.transform(val_full)
        t0 = time.perf_counter()
        lgb = LGBMClassifier(**lgbm_lc_cfg)
        lgb.fit(Xt_tr, y_sub)
        lgb_tr_t = time.perf_counter() - t0
        p_lgb_va = lgb.predict_proba(Xt_va)

        p_hyb_va = 0.60 * p_txt_va + 0.40 * p_lgb_va
        total_t = time.perf_counter() - t_start
        peak_rss_mb = _get_peak_rss_mb()

        f1_txt = float(f1_score(y_val_f, p_txt_va.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))
        f1_lgb = float(f1_score(y_val_f, p_lgb_va.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))
        f1_hyb = float(f1_score(y_val_f, p_hyb_va.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))
        acc_hyb = float(np.mean((p_hyb_va.argmax(axis=1) + 1) == y_val_f))

        lc_rows.append(
            {
                "train_size": actual_n,
                "branch_a_text_val_mf1": round(f1_txt, 5),
                "branch_b_struct_lgbm_val_mf1": round(f1_lgb, 5),
                "hybrid_softvote_val_mf1": round(f1_hyb, 5),
                "hybrid_softvote_val_acc": round(acc_hyb, 5),
                "text_train_sec": round(txt_tr_t, 2),
                "lgbm_train_sec": round(lgb_tr_t, 2),
                "total_pipeline_sec": round(total_t, 2),
                "peak_rss_mb": peak_rss_mb,
            }
        )
        pd.DataFrame(lc_rows).to_csv(V2_DIR / "learning_curves_scale.csv", index=False)
        print(
            f"  N={actual_n:7,d} | Text MF1={f1_txt:.4f} | Struct LGBM MF1={f1_lgb:.4f} | "
            f"Hybrid MF1={f1_hyb:.4f} | Hybrid Acc={acc_hyb:.4f} | {total_t:.1f}s | PeakRSS={peak_rss_mb:.0f}MB",
            flush=True,
        )

        if n_sz >= len(train_full):
            full_tb = tb
            full_clf_text = clf_txt
            full_p_text_val = p_txt_va
            t1 = time.perf_counter()
            Xs_te = tb.transform(test_full)
            full_p_text_test = clf_txt.predict_proba(Xs_te)
            full_text_inf_t = time.perf_counter() - t1
            full_text_tr_t = txt_tr_t

            full_struct_ext = ex
            full_X_tr_struct = Xt_tr
            full_X_va_struct = Xt_va
            t1 = time.perf_counter()
            full_X_te_struct = ex.transform(test_full)
            full_p_lgbm_b_test = lgb.predict_proba(full_X_te_struct)
            full_lgbm_b_inf_t = time.perf_counter() - t1
            full_lgbm_b = lgb
            full_p_lgbm_b_val = p_lgb_va
            full_lgbm_b_tr_t = lgb_tr_t
            del Xs_tr, Xs_va, Xs_te
        else:
            del sub_df, tb, Xs_tr, Xs_va, clf_txt, ex, Xt_tr, Xt_va, lgb
        gc.collect()

    lc_df = pd.DataFrame(lc_rows)
    lc_df.to_csv(V2_DIR / "learning_curves_scale.csv", index=False)

    # Plot 18: Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(lc_df["train_size"] / 1000, lc_df["branch_a_text_val_mf1"], "o-", label="Branch A: Sparse Text", color="#457b9d", linewidth=2)
    axes[0].plot(lc_df["train_size"] / 1000, lc_df["branch_b_struct_lgbm_val_mf1"], "s-", label="Branch B: Enhanced Struct LGBM", color="#2a9d8f", linewidth=2)
    axes[0].plot(lc_df["train_size"] / 1000, lc_df["hybrid_softvote_val_mf1"], "D-", label="Hybrid Soft-Vote (Text+LGBM)", color="#e76f51", linewidth=2.4)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training Set Size (Thousands, log scale)")
    axes[0].set_ylabel("Validation Macro F1 (107,726 products)")
    axes[0].set_title("Learning Curves Across Scale (10k -> 754k)", fontweight="bold")
    axes[0].legend()

    axes[1].plot(lc_df["train_size"] / 1000, lc_df["total_pipeline_sec"], "o-", color="#264653", linewidth=2, label="Total Pipeline Time (s)")
    axes[1].set_xlabel("Training Set Size (Thousands)")
    axes[1].set_ylabel("Wall-Clock Time (seconds)")
    axes[1].set_title("Compute Cost vs Training Size", fontweight="bold")
    ax2 = axes[1].twinx()
    ax2.plot(lc_df["train_size"] / 1000, lc_df["peak_rss_mb"], "s--", color="#e9c46a", linewidth=2, label="Peak OS Memory (MB)")
    ax2.set_ylabel("Peak OS RSS Memory (MB)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "18_learning_curves_scale.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # PART 2: Full-Scale (754k) 4-Fold OOF Hybrid Text-Informed Models
    # ------------------------------------------------------------------
    print("\n[PART 2] Generating 4-fold StratifiedGroupKFold OOF for Full 754k Branch A...", flush=True)
    assert full_p_text_val is not None and full_p_text_test is not None
    assert full_X_tr_struct is not None and full_X_va_struct is not None and full_X_te_struct is not None

    groups_f = train_full["split_group_id"].to_numpy()
    sgkf4 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    text_oof_f = np.zeros((len(train_full), 4), dtype=np.float32)
    t_oof0 = time.perf_counter()
    for fi, (tr_i, va_i) in enumerate(sgkf4.split(train_full, y_train_f, groups_f)):
        tb_k = SparseTextFeatureBuilder(word_max_features=50_000, char_max_features=50_000).fit(train_full.iloc[tr_i])
        Xk_tr = tb_k.transform(train_full.iloc[tr_i])
        Xk_va = tb_k.transform(train_full.iloc[va_i])
        clf_k = CalibratedClassifierCV(LinearSVC(C=0.5, tol=1e-3, random_state=SEED), cv=2, method="sigmoid")
        clf_k.fit(Xk_tr, y_train_f[tr_i])
        text_oof_f[va_i] = clf_k.predict_proba(Xk_va).astype(np.float32)
        print(f"  Full-754k OOF Fold {fi+1}/4 done ({time.perf_counter()-t_oof0:.1f}s elapsed).", flush=True)
        del tb_k, Xk_tr, Xk_va, clf_k
        gc.collect()

    X_tr_f_inf = np.hstack([full_X_tr_struct, text_oof_f]).astype(np.float32)
    X_va_f_inf = np.hstack([full_X_va_struct, full_p_text_val.astype(np.float32)]).astype(np.float32)
    X_te_f_inf = np.hstack([full_X_te_struct, full_p_text_test.astype(np.float32)]).astype(np.float32)

    full_val_rows = []
    full_test_rows = []

    # Record Branch A & Branch B at Full Scale
    full_val_rows.append(evaluate_predictions("Full 754k Branch A: Sparse Word+Char LinearSVC", y_val_f, full_p_text_val.argmax(axis=1) + 1, full_p_text_val, full_text_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val"))
    full_test_rows.append(evaluate_predictions("Full 754k Branch A: Sparse Word+Char LinearSVC", y_test_f, full_p_text_test.argmax(axis=1) + 1, full_p_text_test, full_text_tr_t, full_text_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging"))

    full_val_rows.append(evaluate_predictions("Full 754k Branch B: Enhanced Struct LightGBM", y_val_f, full_p_lgbm_b_val.argmax(axis=1) + 1, full_p_lgbm_b_val, full_lgbm_b_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val"))
    full_test_rows.append(evaluate_predictions("Full 754k Branch B: Enhanced Struct LightGBM", y_test_f, full_p_lgbm_b_test.argmax(axis=1) + 1, full_p_lgbm_b_test, full_lgbm_b_tr_t, full_lgbm_b_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging"))

    # Full Text-Informed LightGBM
    print("  -> Training Full 754k Text-Informed LightGBM (raw_text_packaging)...", flush=True)
    t0 = time.perf_counter()
    lgbm_f = LGBMClassifier(n_estimators=550, num_leaves=127, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=0.5, min_child_samples=20, random_state=SEED, n_jobs=12, verbose=-1)
    lgbm_f.fit(X_tr_f_inf, y_train_f)
    tr_t_lf = time.perf_counter() - t0
    p_lf_va = lgbm_f.predict_proba(X_va_f_inf)
    t1 = time.perf_counter(); p_lf_te = lgbm_f.predict_proba(X_te_f_inf); inf_t_lf = time.perf_counter() - t1
    rv_lf = evaluate_predictions("Full 754k Text-Informed LightGBM", y_val_f, p_lf_va.argmax(axis=1) + 1, p_lf_va, tr_t_lf, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_lf = evaluate_predictions("Full 754k Text-Informed LightGBM", y_test_f, p_lf_te.argmax(axis=1) + 1, p_lf_te, tr_t_lf, inf_t_lf, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    full_val_rows.append(rv_lf); full_test_rows.append(rt_lf)
    save_model_artifacts(rt_lf, V2_DIR / "confusion_matrices", classes=NOVA_CLASSES)
    print(f"     Full Text-Informed LightGBM -> Val MF1={rv_lf['macro_f1']:.4f} | Test MF1={rt_lf['macro_f1']:.4f} | Test Acc={rt_lf['accuracy']:.4f}", flush=True)

    # Full Text-Informed XGBoost
    print("  -> Training Full 754k Text-Informed XGBoost (raw_text_packaging)...", flush=True)
    t0 = time.perf_counter()
    xgb_f = XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.08, subsample=0.82, colsample_bytree=0.85, reg_alpha=0.02, reg_lambda=0.4, min_child_weight=5, gamma=0.2, tree_method="hist", eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0)
    xgb_f.fit(X_tr_f_inf, y_train_f - 1)
    tr_t_xf = time.perf_counter() - t0
    p_xf_va = xgb_f.predict_proba(X_va_f_inf)
    t1 = time.perf_counter(); p_xf_te = xgb_f.predict_proba(X_te_f_inf); inf_t_xf = time.perf_counter() - t1
    rv_xf = evaluate_predictions("Full 754k Text-Informed XGBoost", y_val_f, p_xf_va.argmax(axis=1) + 1, p_xf_va, tr_t_xf, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_xf = evaluate_predictions("Full 754k Text-Informed XGBoost", y_test_f, p_xf_te.argmax(axis=1) + 1, p_xf_te, tr_t_xf, inf_t_xf, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    full_val_rows.append(rv_xf); full_test_rows.append(rt_xf)
    save_model_artifacts(rt_xf, V2_DIR / "confusion_matrices", classes=NOVA_CLASSES)
    print(f"     Full Text-Informed XGBoost  -> Val MF1={rv_xf['macro_f1']:.4f} | Test MF1={rt_xf['macro_f1']:.4f} | Test Acc={rt_xf['accuracy']:.4f}", flush=True)

    # Validation-weighted Hybrid 3-Model Blend (Text + LGBM + XGB)
    va_st = np.stack([full_p_text_val, p_lf_va, p_xf_va], axis=-1)
    te_st = np.stack([full_p_text_test, p_lf_te, p_xf_te], axis=-1)
    best_w3, best_vf1_3 = np.array([0.1, 0.45, 0.45]), -1.0
    for wm in [0.0, 0.05, 0.1, 0.15, 0.2]:
        for wl in np.linspace(0.2, 0.8, 13):
            wx = 1.0 - wm - wl
            if wx < -1e-9:
                continue
            w = np.array([wm, wl, max(0.0, wx)])
            comb = np.tensordot(va_st, w, axes=([-1], [0]))
            sc = float(f1_score(y_val_f, comb.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))
            if sc > best_vf1_3:
                best_vf1_3 = sc
                best_w3 = w

    p_hyb3_va = np.tensordot(va_st, best_w3, axes=([-1], [0]))
    p_hyb3_te = np.tensordot(te_st, best_w3, axes=([-1], [0]))
    rv_h3 = evaluate_predictions("Full 754k Hybrid Blend (Text+LGBM+XGB)", y_val_f, p_hyb3_va.argmax(axis=1) + 1, p_hyb3_va, tr_t_lf + tr_t_xf + full_text_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_h3 = evaluate_predictions("Full 754k Hybrid Blend (Text+LGBM+XGB)", y_test_f, p_hyb3_te.argmax(axis=1) + 1, p_hyb3_te, tr_t_lf + tr_t_xf + full_text_tr_t, inf_t_lf + inf_t_xf + full_text_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    full_val_rows.append(rv_h3); full_test_rows.append(rt_h3)
    save_model_artifacts(rt_h3, V2_DIR / "confusion_matrices", classes=NOVA_CLASSES)
    plot_confusion_matrix(rt_h3["confusion_matrix"], "Full 754k Hybrid Blend (raw_text_packaging)", V2_DIR / "confusion_matrices" / "full_754k_hybrid_raw_text_cm.png")
    print(f"     Full 754k Hybrid Blend w={np.round(best_w3, 3)} -> Val MF1={rv_h3['macro_f1']:.4f} | Test MF1={rt_h3['macro_f1']:.4f} | Test Acc={rt_h3['accuracy']:.4f}", flush=True)

    # Free raw_text heavy matrices before running strict & extended regimes
    del full_X_tr_struct, full_X_va_struct, full_X_te_struct, X_tr_f_inf, X_va_f_inf, X_te_f_inf, lgbm_f, xgb_f
    gc.collect()

    # Run Full 754k Text-Informed LightGBM on strict_packaging and extended_metadata
    for regime in ("strict_packaging", "extended_metadata"):
        print(f"  -> Training Full 754k Text-Informed LightGBM ({regime})...", flush=True)
        ex_r = EnhancedStructuredExtractor(feature_mode=regime, missing_strategy="native_nan_all_flags", svd_components=48, seed=SEED)
        Xtr_r = np.hstack([ex_r.fit_transform(train_full), text_oof_f]).astype(np.float32)
        Xva_r = np.hstack([ex_r.transform(val_full), full_p_text_val.astype(np.float32)]).astype(np.float32)
        Xte_r = np.hstack([ex_r.transform(test_full), full_p_text_test.astype(np.float32)]).astype(np.float32)

        t0 = time.perf_counter()
        lgb_r = LGBMClassifier(n_estimators=550, num_leaves=127, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=0.5, min_child_samples=20, random_state=SEED, n_jobs=12, verbose=-1)
        lgb_r.fit(Xtr_r, y_train_f)
        tr_t_r = time.perf_counter() - t0
        pr_va = lgb_r.predict_proba(Xva_r)
        t1 = time.perf_counter(); pr_te = lgb_r.predict_proba(Xte_r); inf_t_r = time.perf_counter() - t1

        rv_r = evaluate_predictions(f"Full 754k Text-Informed LightGBM ({regime})", y_val_f, pr_va.argmax(axis=1) + 1, pr_va, tr_t_r, 0.0, classes=NOVA_CLASSES, feature_regime=f"{regime}_val")
        rt_r = evaluate_predictions(f"Full 754k Text-Informed LightGBM ({regime})", y_test_f, pr_te.argmax(axis=1) + 1, pr_te, tr_t_r, inf_t_r, classes=NOVA_CLASSES, feature_regime=regime)
        full_val_rows.append(rv_r); full_test_rows.append(rt_r)
        save_model_artifacts(rt_r, V2_DIR / "confusion_matrices", classes=NOVA_CLASSES)
        print(f"     [{regime}] Val MF1={rv_r['macro_f1']:.4f} | Test MF1={rt_r['macro_f1']:.4f} | Test Acc={rt_r['accuracy']:.4f}", flush=True)
        del ex_r, Xtr_r, Xva_r, Xte_r, lgb_r
        gc.collect()

    # Save Final Full-Scale Tables
    full_val_df = results_to_dataframe(full_val_rows)
    full_test_df = results_to_dataframe(full_test_rows)
    full_val_df.to_csv(V2_DIR / "fullscale_val_results.csv", index=False)
    full_test_df.to_csv(V2_DIR / "fullscale_test_results.csv", index=False)

    with open(V2_DIR / "fullscale_blend_weights.json", "w", encoding="utf-8") as f:
        json.dump({"weights_text_lgbm_xgb": [round(float(x), 4) for x in best_w3], "val_macro_f1": best_vf1_3}, f, indent=2)

    print("\n" + "=" * 78)
    print("FULL-SCALE 1.08M FINAL TEST RESULTS (754k train / 215k test)")
    print("=" * 78)
    for _, r in full_test_df.iterrows():
        print(
            f"  {r['model']:50s} | Acc={r['accuracy']:.4f} | MF1={r['macro_f1']:.4f} | "
            f"AUC={r['roc_auc_ovr_macro']:.4f} | SCER={r['scer']:.4f}"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
