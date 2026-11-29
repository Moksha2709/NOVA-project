"""
Stage 5b: Three ML Improvements
  1. Cleanlab — noisy label detection and cleaning on train_bench
  2. Optuna   — Bayesian hyperparameter search for XGBoost and LightGBM
  3. Stacking — two-level meta-learner ensemble (Logistic Regression on OOF proba)

All three operate STRICTLY on training data.
Validation set is used only for Optuna objective evaluation and stacking meta-learner
  out-of-fold generation.
Test set is NEVER used for any fitting, tuning, or model selection here.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe, save_model_artifacts
from src.feature_engineering import PackagingFeatureExtractor
from src.visualization import plot_confusion_matrix

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
BEST_DIR = RESULTS_DIR / "best_model"
IMPROVEMENTS_DIR = RESULTS_DIR / "improvements"


def _slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("%", "pct")
    )


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — CLEANLAB: Noisy Label Detection
# ─────────────────────────────────────────────────────────────────────────────

def run_cleanlab_cleaning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Use Cleanlab's Confident Learning to detect and remove mislabelled training
    samples.  Returns cleaned (X, y) arrays and a diagnostics dict.

    How it works:
      1. Run 5-fold stratified cross-validation, collecting out-of-fold (OOF)
         predicted probabilities from a fast LightGBM — probabilities never
         evaluated on data the model was trained on.
      2. Feed those OOF probabilities into cleanlab.filter.find_label_issues().
         Cleanlab estimates a 4×4 joint noise matrix and flags samples where the
         predicted class distribution is inconsistent with the given label.
      3. Remove flagged rows from X_train / y_train.

    The test set is NEVER touched here.
    """
    try:
        from cleanlab.filter import find_label_issues
    except ImportError:
        print("[Cleanlab] cleanlab not installed — skipping. Run: pip install cleanlab")
        return X_train, y_train, {"skipped": True}

    print(f"\n[Cleanlab] Running 5-fold OOF probability generation on {len(y_train):,} training samples…", flush=True)

    # Convert labels 1-4 → 0-3 for cleanlab (expects 0-indexed)
    y_zero = y_train - 1
    n_classes = 4
    oof_proba = np.zeros((len(y_zero), n_classes), dtype=np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_zero)):
        lgbm_oof = LGBMClassifier(
            n_estimators=200,
            num_leaves=63,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=1,          # n_jobs=1 avoids Windows multiprocessing spawn hang
            verbose=-1,
        )
        lgbm_oof.fit(X_train[tr_idx], y_zero[tr_idx])
        oof_proba[va_idx] = lgbm_oof.predict_proba(X_train[va_idx]).astype(np.float32)
        print(f"  Fold {fold_i + 1}/5 done.", flush=True)

    # Clip tiny values to avoid log(0) issues inside cleanlab
    oof_proba = np.clip(oof_proba, 1e-6, 1.0)
    # Re-normalise rows so they sum to 1
    oof_proba /= oof_proba.sum(axis=1, keepdims=True)

    print("[Cleanlab] Identifying label issues…", flush=True)
    issue_idx = find_label_issues(
        labels=y_zero,
        pred_probs=oof_proba,
        return_indices_ranked_by="self_confidence",
        filter_by="prune_by_noise_rate",
        n_jobs=1,   # Windows: disable multiprocessing to avoid spawn crash
    )

    n_issues = len(issue_idx)
    pct_issues = 100.0 * n_issues / len(y_zero)
    print(f"[Cleanlab] Found {n_issues:,} potential label issues ({pct_issues:.2f}% of training set).", flush=True)

    # Class breakdown of flagged samples
    class_breakdown = {
        f"nova_{c+1}_flagged": int((y_zero[issue_idx] == c).sum()) for c in range(4)
    }

    # Build cleaned arrays (keep everything NOT flagged)
    keep_mask = np.ones(len(y_train), dtype=bool)
    keep_mask[issue_idx] = False
    X_clean = X_train[keep_mask]
    y_clean = y_train[keep_mask]

    summary = {
        "original_train_size": int(len(y_train)),
        "issues_flagged": int(n_issues),
        "pct_flagged": round(pct_issues, 3),
        "cleaned_train_size": int(len(y_clean)),
        "class_breakdown_flagged": class_breakdown,
    }
    print(f"[Cleanlab] Cleaned training set: {len(y_clean):,} samples "
          f"(removed {n_issues:,}, kept {keep_mask.sum():,}).", flush=True)
    return X_clean, y_clean, summary


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — OPTUNA: Bayesian Hyperparameter Search
# ─────────────────────────────────────────────────────────────────────────────

def _xgb_objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> float:
    """XGBoost Optuna objective — maximise validation Macro F1."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500),
        "max_depth": trial.suggest_int("max_depth", 4, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "gamma": trial.suggest_float("gamma", 0.0, 2.0),
    }
    clf = XGBClassifier(
        **params,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )
    # Labels 1-4 → 0-3 for XGBoost
    clf.fit(X_train, y_train - 1)
    preds = clf.predict(X_val) + 1  # back to 1-4
    return float(f1_score(y_val, preds, labels=NOVA_CLASSES, average="macro", zero_division=0))


def _lgbm_objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> float:
    """LightGBM Optuna objective — maximise validation Macro F1."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500),
        "num_leaves": trial.suggest_int("num_leaves", 31, 200),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
    }
    clf = LGBMClassifier(**params, random_state=seed, n_jobs=-1, verbose=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    return float(f1_score(y_val, preds, labels=NOVA_CLASSES, average="macro", zero_division=0))


def run_optuna_tuning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 60,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Run Optuna Bayesian optimisation for both XGBoost and LightGBM.
    Optimisation uses ONLY training data for fitting and validation data for scoring.
    Test set is never used here.

    Returns best params for each model and the best validation Macro F1 achieved.
    """
    print(f"\n[Optuna] Starting Bayesian hyperparameter search ({n_trials} trials per model)…", flush=True)

    def _progress_callback(study: optuna.Study, trial: optuna.Trial) -> None:
        if (trial.number + 1) % 5 == 0 or trial.number == 0:
            print(f"  Trial {trial.number + 1}/{n_trials}  value={trial.value:.4f}  "
                  f"best={study.best_value:.4f}", flush=True)

    # XGBoost study
    xgb_study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    xgb_study.optimize(
        lambda trial: _xgb_objective(trial, X_train, y_train, X_val, y_val, seed),
        n_trials=n_trials,
        callbacks=[_progress_callback],
        show_progress_bar=False,
    )
    best_xgb_params = xgb_study.best_params
    best_xgb_val_f1 = xgb_study.best_value
    print(f"[Optuna XGBoost] Best Val Macro F1 = {best_xgb_val_f1:.4f}", flush=True)
    print(f"  Best params: {best_xgb_params}", flush=True)

    # LightGBM study
    lgbm_study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed + 1),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    lgbm_study.optimize(
        lambda trial: _lgbm_objective(trial, X_train, y_train, X_val, y_val, seed),
        n_trials=n_trials,
        callbacks=[_progress_callback],
        show_progress_bar=False,
    )
    best_lgbm_params = lgbm_study.best_params
    best_lgbm_val_f1 = lgbm_study.best_value
    print(f"[Optuna LightGBM] Best Val Macro F1 = {best_lgbm_val_f1:.4f}", flush=True)
    print(f"  Best params: {best_lgbm_params}", flush=True)

    return {
        "xgboost": {"best_params": best_xgb_params, "best_val_macro_f1": best_xgb_val_f1},
        "lightgbm": {"best_params": best_lgbm_params, "best_val_macro_f1": best_lgbm_val_f1},
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — STACKING: Two-Level Meta-Learner Ensemble
# ─────────────────────────────────────────────────────────────────────────────

def run_stacking(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    xgb_params: dict[str, Any],
    lgbm_params: dict[str, Any],
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Two-level stacked generalisation:

    Level-1 base learners: XGBoost, LightGBM, trained with Optuna best params.
    Level-2 meta-learner:  Logistic Regression trained on out-of-fold (OOF)
                           probability predictions from level-1 models.

    Critical discipline:
      - OOF predictions generated via 5-fold CV strictly inside training data.
      - Meta-learner fitted on OOF train predictions.
      - Meta-learner evaluated on val (for model selection) and test (final).
      - Test set is NEVER used for fitting any layer.
    """
    print("\n[Stacking] Building two-level stacked ensemble…", flush=True)
    n_classes = len(NOVA_CLASSES)
    n_train = len(y_train)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # ── Level-1: generate OOF predictions on train ──
    xgb_oof = np.zeros((n_train, n_classes), dtype=np.float32)
    lgbm_oof = np.zeros((n_train, n_classes), dtype=np.float32)

    print("[Stacking] Generating OOF predictions (5-fold CV on training set)…", flush=True)
    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        # XGBoost fold
        xgb_fold = XGBClassifier(
            **xgb_params,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        xgb_fold.fit(X_train[tr_idx], y_train[tr_idx] - 1)
        xgb_oof[va_idx] = xgb_fold.predict_proba(X_train[va_idx]).astype(np.float32)

        # LightGBM fold
        lgbm_fold = LGBMClassifier(**lgbm_params, random_state=seed, n_jobs=-1, verbose=-1)
        lgbm_fold.fit(X_train[tr_idx], y_train[tr_idx])
        lgbm_oof[va_idx] = lgbm_fold.predict_proba(X_train[va_idx]).astype(np.float32)

        print(f"  Stacking fold {fold_i + 1}/5 done.", flush=True)

    # Stack OOF meta-features: [XGB_proba(4) | LGBM_proba(4)] = 8 features per sample
    meta_X_train = np.hstack([xgb_oof, lgbm_oof])

    # ── Level-1: generate held-out predictions on val & test ──
    print("[Stacking] Fitting full level-1 models on all training data for val/test prediction…", flush=True)
    xgb_full = XGBClassifier(
        **xgb_params,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_full.fit(X_train, y_train - 1)
    xgb_val_proba = xgb_full.predict_proba(X_val).astype(np.float32)
    xgb_test_proba = xgb_full.predict_proba(X_test).astype(np.float32)

    lgbm_full = LGBMClassifier(**lgbm_params, random_state=seed, n_jobs=-1, verbose=-1)
    lgbm_full.fit(X_train, y_train)
    lgbm_val_proba = lgbm_full.predict_proba(X_val).astype(np.float32)
    lgbm_test_proba = lgbm_full.predict_proba(X_test).astype(np.float32)

    meta_X_val = np.hstack([xgb_val_proba, lgbm_val_proba])
    meta_X_test = np.hstack([xgb_test_proba, lgbm_test_proba])

    # ── Level-2: meta-learner (Logistic Regression) ──
    # Fit on OOF meta-features, evaluate on val to pick C, then evaluate on test
    print("[Stacking] Training meta-learner (Logistic Regression) on OOF features…", flush=True)
    best_meta_f1, best_C = -1.0, 1.0
    for C in [0.01, 0.1, 0.5, 1.0, 5.0]:
        scaler = StandardScaler()
        mX_tr_sc = scaler.fit_transform(meta_X_train)
        mX_va_sc = scaler.transform(meta_X_val)
        meta_lr = LogisticRegression(C=C, max_iter=400, random_state=seed, multi_class="multinomial")
        meta_lr.fit(mX_tr_sc, y_train)
        val_preds = meta_lr.predict(mX_va_sc)
        val_f1 = float(f1_score(y_val, val_preds, labels=NOVA_CLASSES, average="macro", zero_division=0))
        print(f"  Meta LR C={C}: Val Macro F1 = {val_f1:.4f}", flush=True)
        if val_f1 > best_meta_f1:
            best_meta_f1 = val_f1
            best_C = C

    # Fit final meta-learner with best C
    best_scaler = StandardScaler()
    meta_X_train_sc = best_scaler.fit_transform(meta_X_train)
    meta_X_val_sc = best_scaler.transform(meta_X_val)
    meta_X_test_sc = best_scaler.transform(meta_X_test)

    best_meta_lr = LogisticRegression(C=best_C, max_iter=400, random_state=seed, multi_class="multinomial")
    best_meta_lr.fit(meta_X_train_sc, y_train)

    # Val predictions (for model selection reporting)
    val_preds = best_meta_lr.predict(meta_X_val_sc)
    val_proba = best_meta_lr.predict_proba(meta_X_val_sc)
    val_f1 = float(f1_score(y_val, val_preds, labels=NOVA_CLASSES, average="macro", zero_division=0))

    # Test predictions (final evaluation — test set used ONCE here, never for fitting)
    test_preds = best_meta_lr.predict(meta_X_test_sc)
    test_proba = best_meta_lr.predict_proba(meta_X_test_sc)
    test_f1 = float(f1_score(y_test, test_preds, labels=NOVA_CLASSES, average="macro", zero_division=0))

    print(f"\n[Stacking] FINAL RESULTS:")
    print(f"  Val  Macro F1 = {val_f1:.4f}")
    print(f"  Test Macro F1 = {test_f1:.4f}")

    return {
        "meta_learner": best_meta_lr,
        "meta_scaler": best_scaler,
        "xgb_full": xgb_full,
        "lgbm_full": lgbm_full,
        "val_preds": val_preds,
        "val_proba": val_proba,
        "test_preds": test_preds,
        "test_proba": test_proba,
        "best_meta_C": best_C,
        "val_macro_f1": val_f1,
        "test_macro_f1": test_f1,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_improvements(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    improvements_dir: Path = IMPROVEMENTS_DIR,
    n_optuna_trials: int = 60,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Run all three improvements in sequence:
      1. Cleanlab noisy label cleaning → produces cleaned X_train / y_train
      2. Optuna hyperparameter search  → produces best XGBoost + LightGBM params
      3. Stacking meta-learner         → produces final two-level ensemble

    Results saved to results/improvements/
    """
    improvements_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = improvements_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)

    # ── Load data ──
    print("[Improvements] Loading benchmark splits…", flush=True)
    train_raw = pd.read_parquet(processed_dir / "train_bench.parquet")
    val_raw   = pd.read_parquet(processed_dir / "val_bench.parquet")
    test_raw  = pd.read_parquet(processed_dir / "test_bench.parquet")

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val   = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test  = test_raw["nova_group"].to_numpy(dtype=np.int64)

    # ── Build features (fit extractor on train only) ──
    print("[Improvements] Building raw_text_packaging features (train fit only)…", flush=True)
    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=False)
    X_train = ext.fit_transform(train_raw).astype(np.float32)
    X_val   = ext.transform(val_raw).astype(np.float32)
    X_test  = ext.transform(test_raw).astype(np.float32)

    summary: dict[str, Any] = {}

    # ─── STEP 1: Cleanlab ───────────────────────────────────────────────────
    print("\n" + "="*60, flush=True)
    print("STEP 1: Cleanlab Noisy Label Cleaning", flush=True)
    print("="*60, flush=True)
    X_clean, y_clean, cleanlab_summary = run_cleanlab_cleaning(X_train, y_train, seed=seed)
    summary["cleanlab"] = cleanlab_summary

    # ─── STEP 2: Optuna ────────────────────────────────────────────────────
    print("\n" + "="*60, flush=True)
    print("STEP 2: Optuna Bayesian Hyperparameter Search", flush=True)
    print("="*60, flush=True)
    # Run Optuna on CLEANED training data, evaluate on (unchanged) val set
    optuna_results = run_optuna_tuning(
        X_clean, y_clean, X_val, y_val,
        n_trials=n_optuna_trials,
        seed=seed,
    )
    summary["optuna"] = optuna_results

    best_xgb_params = optuna_results["xgboost"]["best_params"]
    best_lgbm_params = optuna_results["lightgbm"]["best_params"]

    # ── Evaluate each Optuna-tuned model individually on val + test ──
    print("\n[Improvements] Evaluating Optuna-tuned models on val and test splits…", flush=True)
    imp_val_results: list[dict] = []
    imp_test_results: list[dict] = []

    # Optuna XGBoost
    t0 = time.perf_counter()
    xgb_opt = XGBClassifier(
        **best_xgb_params, tree_method="hist", eval_metric="mlogloss",
        random_state=seed, n_jobs=-1, verbosity=0,
    )
    xgb_opt.fit(X_clean, y_clean - 1)
    tr_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    xgb_val_p = xgb_opt.predict(X_val) + 1
    xgb_val_pr = xgb_opt.predict_proba(X_val)
    vi = time.perf_counter() - t1

    t2 = time.perf_counter()
    xgb_test_p = xgb_opt.predict(X_test) + 1
    xgb_test_pr = xgb_opt.predict_proba(X_test)
    ti = time.perf_counter() - t2

    rv = evaluate_predictions("XGBoost (Optuna+Cleanlab)", y_val, xgb_val_p, xgb_val_pr, tr_t, vi,
                              classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt = evaluate_predictions("XGBoost (Optuna+Cleanlab)", y_test, xgb_test_p, xgb_test_pr, tr_t, ti,
                              classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    imp_val_results.append(rv)
    imp_test_results.append(rt)
    save_model_artifacts(rt, cm_dir, classes=NOVA_CLASSES)
    plot_confusion_matrix(rt["confusion_matrix"], "XGBoost (Optuna+Cleanlab)",
                          cm_dir / "xgboost_optuna_cleanlab_cm.png")
    print(f"[XGBoost Optuna+Cleanlab] Val MF1={rv['macro_f1']:.4f} | Test MF1={rt['macro_f1']:.4f} "
          f"| Test Acc={rt['accuracy']:.4f}", flush=True)

    # Optuna LightGBM
    t0 = time.perf_counter()
    lgbm_opt = LGBMClassifier(**best_lgbm_params, random_state=seed, n_jobs=-1, verbose=-1)
    lgbm_opt.fit(X_clean, y_clean)
    tr_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    lgbm_val_p = lgbm_opt.predict(X_val).astype(int)
    lgbm_val_pr = lgbm_opt.predict_proba(X_val)
    vi = time.perf_counter() - t1

    t2 = time.perf_counter()
    lgbm_test_p = lgbm_opt.predict(X_test).astype(int)
    lgbm_test_pr = lgbm_opt.predict_proba(X_test)
    ti = time.perf_counter() - t2

    rv = evaluate_predictions("LightGBM (Optuna+Cleanlab)", y_val, lgbm_val_p, lgbm_val_pr, tr_t, vi,
                              classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt = evaluate_predictions("LightGBM (Optuna+Cleanlab)", y_test, lgbm_test_p, lgbm_test_pr, tr_t, ti,
                              classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    imp_val_results.append(rv)
    imp_test_results.append(rt)
    save_model_artifacts(rt, cm_dir, classes=NOVA_CLASSES)
    plot_confusion_matrix(rt["confusion_matrix"], "LightGBM (Optuna+Cleanlab)",
                          cm_dir / "lgbm_optuna_cleanlab_cm.png")
    print(f"[LightGBM Optuna+Cleanlab] Val MF1={rv['macro_f1']:.4f} | Test MF1={rt['macro_f1']:.4f} "
          f"| Test Acc={rt['accuracy']:.4f}", flush=True)

    # ─── STEP 3: Stacking ──────────────────────────────────────────────────
    print("\n" + "="*60, flush=True)
    print("STEP 3: Stacked Generalisation (Meta-Learner)", flush=True)
    print("="*60, flush=True)
    stacking_result = run_stacking(
        X_train=X_clean, y_train=y_clean,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        xgb_params=best_xgb_params,
        lgbm_params=best_lgbm_params,
        seed=seed,
    )

    rv = evaluate_predictions(
        "Stacked Ensemble (XGB+LGBM → LR)",
        y_val, stacking_result["val_preds"], stacking_result["val_proba"],
        0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val",
    )
    rt = evaluate_predictions(
        "Stacked Ensemble (XGB+LGBM → LR)",
        y_test, stacking_result["test_preds"], stacking_result["test_proba"],
        0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging",
    )
    imp_val_results.append(rv)
    imp_test_results.append(rt)
    save_model_artifacts(rt, cm_dir, classes=NOVA_CLASSES)
    plot_confusion_matrix(rt["confusion_matrix"], "Stacked Ensemble (XGB+LGBM → LR)",
                          cm_dir / "stacked_ensemble_cm.png")
    print(f"[Stacked Ensemble] Val MF1={rv['macro_f1']:.4f} | Test MF1={rt['macro_f1']:.4f} "
          f"| Test Acc={rt['accuracy']:.4f}", flush=True)

    summary["stacking"] = {
        "best_meta_C": stacking_result["best_meta_C"],
        "val_macro_f1": stacking_result["val_macro_f1"],
        "test_macro_f1": stacking_result["test_macro_f1"],
    }

    # ── Save all improvement results ──
    results_to_dataframe(imp_val_results).to_csv(improvements_dir / "improvements_val_metrics.csv", index=False)
    results_to_dataframe(imp_test_results).to_csv(improvements_dir / "improvements_test_metrics.csv", index=False)

    # Save best improved model
    stacking_artifacts = {
        "meta_learner": stacking_result["meta_learner"],
        "meta_scaler": stacking_result["meta_scaler"],
        "xgb_full": stacking_result["xgb_full"],
        "lgbm_full": stacking_result["lgbm_full"],
        "feature_extractor": ext,
    }
    joblib.dump(stacking_artifacts, improvements_dir / "stacked_ensemble.joblib")
    joblib.dump(xgb_opt, improvements_dir / "xgboost_optuna_cleanlab.joblib")
    joblib.dump(lgbm_opt, improvements_dir / "lgbm_optuna_cleanlab.joblib")
    joblib.dump(ext, improvements_dir / "feature_extractor.joblib")

    with open(improvements_dir / "improvements_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    # ── Print comparison table ──
    print("\n" + "="*60, flush=True)
    print("IMPROVEMENT COMPARISON (Test Set Macro F1)", flush=True)
    print("="*60, flush=True)
    baseline_f1 = 0.9036  # XGBoost original
    for r in imp_test_results:
        delta = r["macro_f1"] - baseline_f1
        sign = "+" if delta >= 0 else ""
        print(f"  {r['model']:<45} Macro F1={r['macro_f1']:.4f}  ({sign}{delta:.4f} vs baseline)")
    print(f"\n  Baseline XGBoost (original):                      Macro F1={baseline_f1:.4f}")

    return summary
