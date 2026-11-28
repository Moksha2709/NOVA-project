"""Stages 5-7 (Second-Round Audited): Strict validation-based selection, val-only calibration, and 4-way provenance benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.evaluation import (
    NOVA_CLASSES,
    evaluate_predictions,
    multiclass_brier_score,
    results_to_dataframe,
    save_model_artifacts,
)
from src.feature_engineering import PackagingFeatureExtractor
from src.visualization import plot_confusion_matrix, plot_model_benchmark

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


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


class SoftVotingWrapper(BaseEstimator, ClassifierMixin):
    """Ensemble that averages predicted class probabilities with validation-learned weights."""

    def __init__(
        self,
        models_dict: dict[str, Any] | None = None,
        weights: np.ndarray | None = None,
    ) -> None:
        self.models_dict = models_dict or {}
        self.weights = weights if weights is not None else np.array([])
        self.classes_ = np.array(NOVA_CLASSES)

    def fit(self, X: Any = None, y: Any = None) -> "SoftVotingWrapper":
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = []
        for m_name in self.models_dict:
            est = self.models_dict[m_name]
            p = np.asarray(est.predict_proba(X), dtype=float)
            probs.append(p)
        stacked = np.stack(probs, axis=-1)
        return np.tensordot(stacked, self.weights, axes=([-1], [0]))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1) + 1


def _prepare_cv_folds(
    train_df: pd.DataFrame,
    feature_mode: str = "raw_text_packaging",
    n_splits: int = 3,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build StratifiedGroupKFold splits and fit PackagingFeatureExtractor STRICTLY inside each fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = train_df["nova_group"].to_numpy(dtype=np.int64)
    groups = train_df["split_group_id"].to_numpy()
    folds = []
    for tr_idx, va_idx in sgkf.split(train_df, y, groups):
        tr_sub = train_df.iloc[tr_idx]
        va_sub = train_df.iloc[va_idx]
        assert set(tr_sub["split_group_id"]).isdisjoint(set(va_sub["split_group_id"])), "CV fold group leak!"
        ext = PackagingFeatureExtractor(feature_mode=feature_mode, as_dataframe=False)
        X_tr = ext.fit_transform(tr_sub)
        X_va = ext.transform(va_sub)
        folds.append((X_tr, y[tr_idx], X_va, y[va_idx]))
    return folds


def _cv_macro_f1(
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    make_estimator: Any,
    zero_indexed: bool = False,
    weight_mode: str | None = None,
) -> tuple[float, float]:
    scores = []
    for X_tr, y_tr, X_va, y_va in folds:
        est = make_estimator()
        y_fit = y_tr - 1 if zero_indexed else y_tr
        sw = None
        if weight_mode == "balanced":
            sw = compute_sample_weight("balanced", y_fit)
        elif weight_mode == "sqrt_balanced":
            sw = np.sqrt(compute_sample_weight("balanced", y_fit))
        if sw is not None:
            est.fit(X_tr, y_fit, sample_weight=sw)
        else:
            est.fit(X_tr, y_fit)
        preds = np.asarray(est.predict(X_va)).ravel().astype(int)
        if zero_indexed:
            preds = preds + 1
        scores.append(float(f1_score(y_va, preds, labels=NOVA_CLASSES, average="macro", zero_division=0)))
    return float(np.mean(scores)), float(np.std(scores))


def _fit_and_eval_split(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    zero_indexed: bool = False,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Fit on train, predict on val and untouched test, timing train and test inference."""
    y_tr = y_train - 1 if zero_indexed else y_train

    t0 = time.perf_counter()
    if sample_weight is not None:
        estimator.fit(X_train, y_tr, sample_weight=sample_weight)
    else:
        estimator.fit(X_train, y_tr)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    yv_pred = np.asarray(estimator.predict(X_val)).ravel().astype(int)
    yv_proba = np.asarray(estimator.predict_proba(X_val), dtype=float)
    val_inf_time = time.perf_counter() - t1

    t2 = time.perf_counter()
    yt_pred = np.asarray(estimator.predict(X_test)).ravel().astype(int)
    yt_proba = np.asarray(estimator.predict_proba(X_test), dtype=float)
    test_inf_time = time.perf_counter() - t2

    if zero_indexed:
        yv_pred = yv_pred + 1
        yt_pred = yt_pred + 1
    return yv_pred, yv_proba, yt_pred, yt_proba, train_time, val_inf_time, test_inf_time


def _tune_decision_tree_cv(
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    plots_dir: Path,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    depths = [8, 12, 16, 22, 28]
    depth_scores = []
    for d in depths:
        mean_sc, std_sc = _cv_macro_f1(
            folds,
            lambda d=d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, min_samples_split=40, random_state=seed),
        )
        depth_scores.append({"max_depth": d, "cv_macro_f1_mean": mean_sc, "cv_macro_f1_std": std_sc})
    best_depth = max(depth_scores, key=lambda x: x["cv_macro_f1_mean"])["max_depth"]

    alpha_scores = []
    for a in [0.0, 1e-5, 5e-5, 1e-4, 3e-4, 1e-3]:
        for cw in [None, "balanced"]:
            mean_sc, std_sc = _cv_macro_f1(
                folds,
                lambda a=a, cw=cw: DecisionTreeClassifier(
                    max_depth=best_depth,
                    min_samples_leaf=20,
                    min_samples_split=40,
                    ccp_alpha=a,
                    class_weight=cw,
                    random_state=seed,
                ),
            )
            alpha_scores.append(
                {"ccp_alpha": a, "class_weight": str(cw), "cv_macro_f1_mean": mean_sc, "cv_macro_f1_std": std_sc}
            )
    best_prune = max(alpha_scores, key=lambda x: x["cv_macro_f1_mean"])
    best_cw = None if best_prune["class_weight"] == "None" else "balanced"

    struct_scores = []
    for crit in ["gini", "entropy"]:
        for mss in [10, 40]:
            for msl in [10, 20]:
                mean_sc, std_sc = _cv_macro_f1(
                    folds,
                    lambda crit=crit, mss=mss, msl=msl: DecisionTreeClassifier(
                        max_depth=best_depth,
                        criterion=crit,
                        min_samples_split=mss,
                        min_samples_leaf=msl,
                        ccp_alpha=best_prune["ccp_alpha"],
                        class_weight=best_cw,
                        random_state=seed,
                    ),
                )
                struct_scores.append(
                    {"criterion": crit, "min_samples_split": mss, "min_samples_leaf": msl, "cv_macro_f1_mean": mean_sc}
                )
    best_struct = max(struct_scores, key=lambda x: x["cv_macro_f1_mean"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        [r["max_depth"] for r in depth_scores],
        [r["cv_macro_f1_mean"] for r in depth_scores],
        marker="o",
        color="#264653",
        linewidth=2,
    )
    axes[0].axvline(best_depth, color="#e76f51", linestyle="--", label=f"Selected depth={best_depth}")
    axes[0].set_title("Decision Tree: Max Depth vs Leak-Free CV Macro F1", fontweight="bold")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("CV Macro F1")
    axes[0].legend()

    for cw_label, color in [("None", "#2a9d8f"), ("balanced", "#e76f51")]:
        sub = [r for r in alpha_scores if r["class_weight"] == cw_label]
        axes[1].plot(
            [str(r["ccp_alpha"]) for r in sub],
            [r["cv_macro_f1_mean"] for r in sub],
            marker="o",
            label=f"class_weight={cw_label}",
            color=color,
            linewidth=2,
        )
    axes[1].set_title(f"Cost-Complexity Pruning (depth={best_depth})", fontweight="bold")
    axes[1].set_xlabel("ccp_alpha")
    axes[1].set_ylabel("CV Macro F1")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "08_decision_tree_depth_pruning.png", dpi=200)
    plt.close(fig)

    best_params = {
        "max_depth": best_depth,
        "criterion": best_struct["criterion"],
        "min_samples_split": best_struct["min_samples_split"],
        "min_samples_leaf": best_struct["min_samples_leaf"],
        "ccp_alpha": best_prune["ccp_alpha"],
        "class_weight": best_cw,
    }
    return best_params, {
        "depth_sweep": depth_scores,
        "pruning_sweep": alpha_scores,
        "structure_sweep": struct_scores,
        "best_params": best_params,
        "best_cv_macro_f1": best_struct["cv_macro_f1_mean"],
    }


def _run_pca_explained_variance(
    X_train: np.ndarray,
    plots_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    pca_full = PCA(random_state=seed)
    pca_full.fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    n_80 = int(np.searchsorted(cum_var, 0.80) + 1)
    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    comps = np.arange(1, len(cum_var) + 1)
    ax.plot(comps, cum_var * 100.0, color="#264653", linewidth=2, label="Cumulative Explained Variance")
    ax.axhline(95.0, color="#e76f51", linestyle="--", label=f"95% threshold ({n_95} components)")
    ax.axhline(90.0, color="#f4a261", linestyle=":", label=f"90% threshold ({n_90} components)")
    ax.axhline(80.0, color="#2a9d8f", linestyle="-.", label=f"80% threshold ({n_80} components)")
    ax.axvline(n_95, color="#e76f51", linestyle="--", alpha=0.5)
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title(
        f"PCA Explained Variance Analysis ({X_train.shape[1]} Raw-Text Packaging Features)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "09_pca_explained_variance.png", dpi=200)
    plt.close(fig)

    return {
        "n_original_features": int(X_train.shape[1]),
        "n_components_80pct": n_80,
        "n_components_90pct": n_90,
        "n_components_95pct": n_95,
        "top_10_pc_var_pct": [round(float(v * 100), 3) for v in pca_full.explained_variance_ratio_[:10]],
    }


def _validation_calibration_protocol(
    best_name: str,
    best_estimator: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_uncal_proba: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_uncal_proba: np.ndarray,
    plots_dir: Path,
    results_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Assess & fit probability calibration strictly on validation data; report validation vs test separately."""
    val_brier_uncal = multiclass_brier_score(y_val, val_uncal_proba, NOVA_CLASSES)
    test_brier_uncal = multiclass_brier_score(y_test, test_uncal_proba, NOVA_CLASSES)

    cal_candidates: dict[str, tuple[float, np.ndarray]] = {"uncalibrated": (val_brier_uncal, val_uncal_proba)}
    is_xgb = "xgb" in best_name.lower()
    y_val_fit = y_val - 1 if is_xgb else y_val

    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    for method in ("sigmoid", "isotonic"):
        oof_proba = np.zeros_like(val_uncal_proba)
        for tr_idx, va_idx in skf.split(X_val, y_val_fit):
            cal = CalibratedClassifierCV(FrozenEstimator(best_estimator), method=method, cv=None)
            cal.fit(X_val[tr_idx], y_val_fit[tr_idx])
            oof_proba[va_idx] = cal.predict_proba(X_val[va_idx])
        brier_m = multiclass_brier_score(y_val, oof_proba, NOVA_CLASSES)
        cal_candidates[method] = (brier_m, oof_proba)

    chosen_method = min(cal_candidates.keys(), key=lambda m: cal_candidates[m][0])
    chosen_val_brier = cal_candidates[chosen_method][0]

    fitted_calibrator = None
    if chosen_method != "uncalibrated":
        fitted_calibrator = CalibratedClassifierCV(FrozenEstimator(best_estimator), method=chosen_method, cv=None)
        fitted_calibrator.fit(X_val, y_val_fit)
        test_cal_proba = np.asarray(fitted_calibrator.predict_proba(X_test), dtype=float)
        joblib.dump(fitted_calibrator, results_dir / "best_model" / "val_fitted_calibrator.joblib")
    else:
        test_cal_proba = test_uncal_proba

    test_brier_cal = multiclass_brier_score(y_test, test_cal_proba, NOVA_CLASSES)

    # Plot validation calibration vs final test calibration separately
    y_val_bin = label_binarize(y_val, classes=NOVA_CLASSES)
    y_test_bin = label_binarize(y_test, classes=NOVA_CLASSES)
    cls_colors = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for idx, cls in enumerate(NOVA_CLASSES):
        pt_v, pp_v = calibration_curve(y_val_bin[:, idx], cal_candidates[chosen_method][1][:, idx], n_bins=10, strategy="uniform")
        axes[0].plot(pp_v, pt_v, marker="o", label=f"NOVA {cls}", color=cls_colors[idx], linewidth=1.8)
        pt_t, pp_t = calibration_curve(y_test_bin[:, idx], test_cal_proba[:, idx], n_bins=10, strategy="uniform")
        axes[1].plot(pp_t, pt_t, marker="o", label=f"NOVA {cls}", color=cls_colors[idx], linewidth=1.8)

    for ax, title_txt in [
        (axes[0], f"Validation Calibration ({chosen_method}, Brier={chosen_val_brier:.4f})"),
        (axes[1], f"Untouched Test Calibration ({chosen_method}, Brier={test_brier_cal:.4f})"),
    ]:
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.set_title(title_txt, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Fraction of Positives")
        ax.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(plots_dir / "17_calibration_val_vs_test.png", dpi=200)
    plt.close(fig)

    cal_summary = {
        "model": best_name,
        "val_brier_uncalibrated": round(val_brier_uncal, 5),
        "val_brier_sigmoid_oof": round(cal_candidates["sigmoid"][0], 5),
        "val_brier_isotonic_oof": round(cal_candidates["isotonic"][0], 5),
        "selected_calibration_on_val": chosen_method,
        "test_brier_uncalibrated": round(test_brier_uncal, 5),
        "test_brier_after_val_calibration": round(test_brier_cal, 5),
    }
    with open(results_dir / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)
    return cal_summary


def _plot_roc_pr_curves(
    y_test: np.ndarray,
    proba_dict: dict[str, np.ndarray],
    plots_dir: Path,
) -> None:
    y_bin = label_binarize(y_test, classes=NOVA_CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#e76f51", "#2a9d8f", "#264653", "#f4a261", "#457b9d"]
    for (mname, y_p), col in zip(proba_dict.items(), colors):
        fpr_grid = np.linspace(0, 1, 200)
        mean_tpr = np.zeros_like(fpr_grid)
        for c_idx in range(4):
            fpr, tpr, _ = roc_curve(y_bin[:, c_idx], y_p[:, c_idx])
            mean_tpr += np.interp(fpr_grid, fpr, tpr)
        mean_tpr /= 4.0
        macro_auc = auc(fpr_grid, mean_tpr)
        axes[0].plot(fpr_grid, mean_tpr, label=f"{mname} (Macro AUC={macro_auc:.4f})", color=col, linewidth=2)

        prec, rec, _ = precision_recall_curve(y_bin[:, 3], y_p[:, 3])
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, label=f"{mname} (NOVA4 PR-AUC={pr_auc:.4f})", color=col, linewidth=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Macro-Averaged One-vs-Rest ROC Curves (Untouched Test)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("NOVA 4 Precision-Recall Curves (Untouched Test)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(plots_dir / "16_roc_pr_curves.png", dpi=200)
    plt.close(fig)


def run_benchmark_suite(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = 2026,
) -> pd.DataFrame:
    """Execute validation-selected benchmark on raw_text_packaging + 4-way provenance comparison + 1.08M verification."""
    results_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = results_dir / "confusion_matrices"
    plots_dir = results_dir / "plots"
    best_dir = results_dir / "best_model"
    cm_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_parquet(processed_dir / "train_bench.parquet")
    val_raw = pd.read_parquet(processed_dir / "val_bench.parquet")
    test_raw = pd.read_parquet(processed_dir / "test_bench.parquet")

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_raw["nova_group"].to_numpy(dtype=np.int64)

    print("Building leak-free 3-fold StratifiedGroupKFold CV transforms (raw_text_packaging)...", flush=True)
    raw_folds = _prepare_cv_folds(train_raw, feature_mode="raw_text_packaging", n_splits=3, seed=seed)

    raw_ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=True)
    X_train_df = raw_ext.fit_transform(train_raw)
    X_val_df = raw_ext.transform(val_raw)
    X_test_df = raw_ext.transform(test_raw)
    raw_feature_names = list(X_train_df.columns)

    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_val = X_val_df.to_numpy(dtype=np.float32)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    val_results: list[dict[str, Any]] = []
    test_results: list[dict[str, Any]] = []
    tuning_log: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}
    val_probas: dict[str, np.ndarray] = {}
    test_probas: dict[str, np.ndarray] = {}

    def _record_pair(
        model_name: str,
        yv_p: np.ndarray,
        yv_pr: np.ndarray,
        yt_p: np.ndarray,
        yt_pr: np.ndarray,
        tr_t: float,
        val_inf_t: float,
        test_inf_t: float,
    ) -> None:
        rv = evaluate_predictions(model_name, y_val, yv_p, yv_pr, tr_t, val_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
        rt = evaluate_predictions(model_name, y_test, yt_p, yt_pr, tr_t, test_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
        val_results.append(rv)
        test_results.append(rt)
        val_probas[model_name] = yv_pr
        test_probas[model_name] = yt_pr
        save_model_artifacts(rt, cm_dir, classes=NOVA_CLASSES)
        plot_confusion_matrix(rt["confusion_matrix"], model_name, cm_dir / f"{_slug(model_name)}_cm.png")
        results_to_dataframe(val_results).to_csv(results_dir / "validation_metrics.csv", index=False)
        results_to_dataframe(test_results).to_csv(results_dir / "metrics.csv", index=False)
        print(
            f"[raw_text | {model_name}] ValMF1={rv['macro_f1']:.4f} | TestMF1={rt['macro_f1']:.4f} | "
            f"TestAcc={rt['accuracy']:.4f} | ValBrier={rv['brier_score']:.4f} | Train={tr_t:.2f}s",
            flush=True,
        )

    # 1. Majority Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(dummy, X_train, y_train, X_val, X_test)
    _record_pair("Majority Baseline", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)

    # 2. Decision Tree (fold-wise CV)
    dt_params, dt_info = _tune_decision_tree_cv(raw_folds, plots_dir, seed=seed)
    tuning_log["decision_tree"] = dt_info
    dt_clf = DecisionTreeClassifier(**dt_params, random_state=seed)
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(dt_clf, X_train, y_train, X_val, X_test)
    _record_pair("Decision Tree (Tuned)", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["Decision Tree (Tuned)"] = dt_clf

    # 3. Random Forest (fold-wise CV)
    rf_candidates = list(
        ParameterSampler(
            {
                "n_estimators": [150, 250],
                "max_depth": [20, 30, None],
                "max_features": ["sqrt", 0.2],
                "min_samples_split": [2, 10],
                "min_samples_leaf": [2, 5],
                "class_weight": [None, "balanced_subsample"],
            },
            n_iter=6,
            random_state=seed,
        )
    )
    best_rf_cfg, best_rf_cv = None, -1.0
    for cfg in rf_candidates:
        m_sc, _ = _cv_macro_f1(raw_folds, lambda cfg=cfg: RandomForestClassifier(**cfg, random_state=seed, n_jobs=-1))
        if m_sc > best_rf_cv:
            best_rf_cv = m_sc
            best_rf_cfg = cfg
    assert best_rf_cfg is not None
    tuning_log["random_forest"] = {"best_params": best_rf_cfg, "best_cv_macro_f1": best_rf_cv}
    rf_best = RandomForestClassifier(**best_rf_cfg, random_state=seed, n_jobs=-1)
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(rf_best, X_train, y_train, X_val, X_test)
    _record_pair("Random Forest (Tuned)", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["Random Forest (Tuned)"] = rf_best

    # 4. PCA Explained Variance & Controlled Comparison (No PCA vs PCA)
    pca_info = _run_pca_explained_variance(X_train, plots_dir, seed=seed)
    lr_candidates = [{"C": 0.2, "class_weight": "balanced"}, {"C": 1.0, "class_weight": "balanced"}, {"C": 1.0, "class_weight": None}]
    best_lr_cfg, best_lr_cv = None, -1.0
    for cfg in lr_candidates:
        m_sc, _ = _cv_macro_f1(
            raw_folds,
            lambda cfg=cfg: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, random_state=seed, **cfg))]),
        )
        if m_sc > best_lr_cv:
            best_lr_cv = m_sc
            best_lr_cfg = cfg
    assert best_lr_cfg is not None
    pca_cv_sc, _ = _cv_macro_f1(
        raw_folds,
        lambda: Pipeline(
            [("scaler", StandardScaler()), ("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)), ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg))]
        ),
    )
    tuning_log["pca_analysis"] = {**pca_info, "lr_best_params": best_lr_cfg, "lr_no_pca_cv_macro_f1": best_lr_cv, "lr_with_pca_cv_macro_f1": pca_cv_sc}

    lr_no_pca = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg))])
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(lr_no_pca, X_train, y_train, X_val, X_test)
    _record_pair("Logistic Regression (No PCA)", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["Logistic Regression (No PCA)"] = lr_no_pca

    lr_with_pca = Pipeline(
        [("scaler", StandardScaler()), ("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)), ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg))]
    )
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(lr_with_pca, X_train, y_train, X_val, X_test)
    _record_pair("PCA (95% Var) + Logistic Regression", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["PCA (95% Var) + Logistic Regression"] = lr_with_pca

    # 5a. AdaBoost
    ada_candidates = [
        {"max_depth": 2, "n_estimators": 80, "learning_rate": 0.5},
        {"max_depth": 3, "n_estimators": 140, "learning_rate": 0.5},
    ]
    best_ada_cfg, best_ada_cv = None, -1.0
    for cfg in ada_candidates:
        m_sc, _ = _cv_macro_f1(
            raw_folds,
            lambda cfg=cfg: AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=cfg["max_depth"], random_state=seed),
                n_estimators=cfg["n_estimators"],
                learning_rate=cfg["learning_rate"],
                random_state=seed,
            ),
        )
        if m_sc > best_ada_cv:
            best_ada_cv = m_sc
            best_ada_cfg = cfg
    assert best_ada_cfg is not None
    tuning_log["adaboost"] = {"best_params": best_ada_cfg, "best_cv_macro_f1": best_ada_cv}
    ada_best = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=best_ada_cfg["max_depth"], random_state=seed),
        n_estimators=best_ada_cfg["n_estimators"],
        learning_rate=best_ada_cfg["learning_rate"],
        random_state=seed,
    )
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(ada_best, X_train, y_train, X_val, X_test)
    _record_pair("AdaBoost", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["AdaBoost"] = ada_best

    # 5b. Gradient Boosting (sklearn)
    gb_candidates = [
        {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "max_features": "sqrt"},
        {"n_estimators": 120, "max_depth": 5, "learning_rate": 0.1, "max_features": 0.3},
    ]
    best_gb_cfg, best_gb_cv = None, -1.0
    for cfg in gb_candidates:
        m_sc, _ = _cv_macro_f1(raw_folds, lambda cfg=cfg: GradientBoostingClassifier(**cfg, subsample=0.8, random_state=seed))
        if m_sc > best_gb_cv:
            best_gb_cv = m_sc
            best_gb_cfg = cfg
    assert best_gb_cfg is not None
    tuning_log["gradient_boosting_sklearn"] = {"best_params": best_gb_cfg, "best_cv_macro_f1": best_gb_cv}
    gb_best = GradientBoostingClassifier(**best_gb_cfg, subsample=0.8, random_state=seed)
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(gb_best, X_train, y_train, X_val, X_test)
    _record_pair("Gradient Boosting (sklearn)", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["Gradient Boosting (sklearn)"] = gb_best

    # 5c. XGBoost
    xgb_candidates = [
        {"n_estimators": 400, "max_depth": 7, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "weight_mode": None},
        {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "weight_mode": "sqrt_balanced"},
        {"n_estimators": 400, "max_depth": 7, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "weight_mode": "balanced"},
    ]
    best_xgb_cfg, best_xgb_cv = None, -1.0
    for cfg in xgb_candidates:
        m_sc, _ = _cv_macro_f1(
            raw_folds,
            lambda cfg=cfg: XGBClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                subsample=cfg["subsample"],
                colsample_bytree=cfg["colsample_bytree"],
                tree_method="hist",
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=-1,
            ),
            zero_indexed=True,
            weight_mode=cfg["weight_mode"],
        )
        if m_sc > best_xgb_cv:
            best_xgb_cv = m_sc
            best_xgb_cfg = cfg
    assert best_xgb_cfg is not None
    tuning_log["xgboost"] = {"best_params": best_xgb_cfg, "best_cv_macro_f1": best_xgb_cv}
    xgb_best = XGBClassifier(
        n_estimators=best_xgb_cfg["n_estimators"],
        max_depth=best_xgb_cfg["max_depth"],
        learning_rate=best_xgb_cfg["learning_rate"],
        subsample=best_xgb_cfg["subsample"],
        colsample_bytree=best_xgb_cfg["colsample_bytree"],
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )
    sw_xgb = None
    if best_xgb_cfg["weight_mode"] == "balanced":
        sw_xgb = compute_sample_weight("balanced", y_train - 1)
    elif best_xgb_cfg["weight_mode"] == "sqrt_balanced":
        sw_xgb = np.sqrt(compute_sample_weight("balanced", y_train - 1))
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(xgb_best, X_train, y_train, X_val, X_test, zero_indexed=True, sample_weight=sw_xgb)
    _record_pair("XGBoost", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["XGBoost"] = xgb_best

    # 5d. LightGBM
    lgbm_candidates = [
        {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "class_weight": None},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9, "class_weight": None},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9, "class_weight": "balanced"},
    ]
    best_lgbm_cfg, best_lgbm_cv = None, -1.0
    for cfg in lgbm_candidates:
        m_sc, _ = _cv_macro_f1(raw_folds, lambda cfg=cfg: LGBMClassifier(**cfg, random_state=seed, n_jobs=-1, verbose=-1))
        if m_sc > best_lgbm_cv:
            best_lgbm_cv = m_sc
            best_lgbm_cfg = cfg
    assert best_lgbm_cfg is not None
    tuning_log["lightgbm"] = {"best_params": best_lgbm_cfg, "best_cv_macro_f1": best_lgbm_cv}
    lgbm_best = LGBMClassifier(**best_lgbm_cfg, random_state=seed, n_jobs=-1, verbose=-1)
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(lgbm_best, X_train, y_train, X_val, X_test)
    _record_pair("LightGBM", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["LightGBM"] = lgbm_best

    # 5e. CatBoost
    cb_candidates = [
        {"iterations": 600, "depth": 6, "learning_rate": 0.1, "auto_class_weights": None},
        {"iterations": 700, "depth": 7, "learning_rate": 0.08, "auto_class_weights": "Balanced"},
    ]
    best_cb_cfg, best_cb_cv = None, -1.0
    for cfg in cb_candidates:
        m_sc, _ = _cv_macro_f1(
            raw_folds,
            lambda cfg=cfg: CatBoostClassifier(**cfg, loss_function="MultiClass", random_seed=seed, thread_count=-1, verbose=0),
        )
        if m_sc > best_cb_cv:
            best_cb_cv = m_sc
            best_cb_cfg = cfg
    assert best_cb_cfg is not None
    tuning_log["catboost"] = {"best_params": best_cb_cfg, "best_cv_macro_f1": best_cb_cv}
    cb_best = CatBoostClassifier(**best_cb_cfg, loss_function="MultiClass", random_seed=seed, thread_count=-1, verbose=0)
    yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(cb_best, X_train, y_train, X_val, X_test)
    _record_pair("CatBoost", yvp, yvpr, ytp, ytpr, tr_t, vi, ti)
    trained_models["CatBoost"] = cb_best

    # 5f. Probability-Weighted Ensemble (Soft Voting of Top Gradient Boosters & Forests)
    ens_models = ["XGBoost", "LightGBM", "CatBoost", "Random Forest (Tuned)"]
    avail_models = [m for m in ens_models if m in val_probas and m in test_probas]
    if len(avail_models) >= 2:
        val_stack = np.stack([val_probas[m] for m in avail_models], axis=-1)
        test_stack = np.stack([test_probas[m] for m in avail_models], axis=-1)

        def _neg_val_macro_f1(w_raw: np.ndarray) -> float:
            w = np.exp(w_raw) / np.sum(np.exp(w_raw))
            comb_proba = np.tensordot(val_stack, w, axes=([-1], [0]))
            preds = comb_proba.argmax(axis=1) + 1
            return -float(f1_score(y_val, preds, labels=NOVA_CLASSES, average="macro", zero_division=0))

        init_w = np.zeros(len(avail_models), dtype=float)
        opt_res = minimize(_neg_val_macro_f1, init_w, method="Nelder-Mead", options={"maxiter": 300})
        best_w = np.exp(opt_res.x) / np.sum(np.exp(opt_res.x))
        weight_dict = {m: round(float(w), 4) for m, w in zip(avail_models, best_w)}
        tuning_log["ensemble"] = {"models": avail_models, "validation_optimal_weights": weight_dict}

        yvpr_ens = np.tensordot(val_stack, best_w, axes=([-1], [0]))
        yvp_ens = yvpr_ens.argmax(axis=1) + 1

        ytpr_ens = np.tensordot(test_stack, best_w, axes=([-1], [0]))
        ytp_ens = ytpr_ens.argmax(axis=1) + 1

        ens_train_t = sum(r["train_time_sec"] for r in test_results if r["model"] in avail_models)
        ens_val_inf_t = sum(r["inference_time_sec"] for r in val_results if r["model"] in avail_models)
        ens_test_inf_t = sum(r["inference_time_sec"] for r in test_results if r["model"] in avail_models)

        _record_pair("Ensemble (Soft-Voting)", yvp_ens, yvpr_ens, ytp_ens, ytpr_ens, ens_train_t, ens_val_inf_t, ens_test_inf_t)

        ens_estimator = SoftVotingWrapper(
            models_dict={m: trained_models[m] for m in avail_models},
            weights=best_w,
        )
        trained_models["Ensemble (Soft-Voting)"] = ens_estimator

    # SELECT BEST MODEL STRICTLY FROM VALIDATION METRICS (NEVER FROM TEST!)
    val_metrics_df = results_to_dataframe(val_results)
    test_metrics_df = results_to_dataframe(test_results)
    val_metrics_df.to_csv(results_dir / "validation_metrics.csv", index=False)
    test_metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    plot_model_benchmark(test_metrics_df, plots_dir / "10_model_benchmark_comparison.png")

    best_val_row = val_metrics_df.iloc[0]
    best_name = str(best_val_row["model"])
    best_test_row = test_metrics_df[test_metrics_df["model"] == best_name].iloc[0]
    best_estimator = trained_models[best_name]
    print(f"\n>>> VALIDATION-SELECTED BEST MODEL: {best_name} (Val MacroF1={best_val_row['macro_f1']:.4f} | Test MacroF1={best_test_row['macro_f1']:.4f})", flush=True)

    joblib.dump(best_estimator, best_dir / "best_benchmark_model.joblib")
    joblib.dump(raw_ext, best_dir / "raw_text_feature_extractor.joblib")

    # Calibration protocol strictly using validation split for assessment & fitting
    cal_summary = _validation_calibration_protocol(
        best_name=best_name,
        best_estimator=best_estimator,
        X_val=X_val,
        y_val=y_val,
        val_uncal_proba=val_probas[best_name],
        X_test=X_test,
        y_test=y_test,
        test_uncal_proba=test_probas[best_name],
        plots_dir=plots_dir,
        results_dir=results_dir,
        seed=seed,
    )
    tuning_log["calibration"] = cal_summary

    ordered_probas = {best_name: test_probas[best_name]}
    for k in ("LightGBM", "XGBoost", "Random Forest (Tuned)", "Logistic Regression (No PCA)", "Decision Tree (Tuned)"):
        if k != best_name and k in test_probas:
            ordered_probas[k] = test_probas[k]
    _plot_roc_pr_curves(y_test, ordered_probas, plots_dir)

    # ------------------------------------------------------------------
    # Class Imbalance Strategy Comparison (Evaluated strictly on val_bench)
    # ------------------------------------------------------------------
    print("\n--- Class Imbalance Comparison (Evaluated on Validation Split) ---", flush=True)
    imb_rows = []
    lgbm_base = {k: v for k, v in best_lgbm_cfg.items() if k != "class_weight"}
    for strat_name, cw, sw_mode, undersample in [
        ("Original (Unweighted)", None, None, False),
        ("Balanced Class Weights", "balanced", None, False),
        ("Sqrt-Balanced Sample Weights", None, "sqrt_balanced", False),
        ("Majority Undersampled (NOVA4 <= 2x NOVA3)", None, None, True),
    ]:
        X_imb, y_imb = X_train, y_train
        if undersample:
            rng_u = np.random.default_rng(seed)
            idx_other = np.where(y_train != 4)[0]
            idx_n4 = np.where(y_train == 4)[0]
            keep_n4 = rng_u.choice(idx_n4, size=min(len(idx_n4), 2 * int((y_train == 3).sum())), replace=False)
            keep_all = np.concatenate([idx_other, keep_n4])
            rng_u.shuffle(keep_all)
            X_imb, y_imb = X_train[keep_all], y_train[keep_all]
        sw_imb = np.sqrt(compute_sample_weight("balanced", y_imb)) if sw_mode == "sqrt_balanced" else None
        clf_i = LGBMClassifier(**lgbm_base, class_weight=cw, random_state=seed, n_jobs=-1, verbose=-1)
        t0 = time.perf_counter()
        clf_i.fit(X_imb, y_imb, sample_weight=sw_imb)
        tr_i = time.perf_counter() - t0
        t1 = time.perf_counter()
        yp_v = np.asarray(clf_i.predict(X_val)).ravel().astype(int)
        ypr_v = np.asarray(clf_i.predict_proba(X_val), dtype=float)
        inf_i = time.perf_counter() - t1
        r_i = evaluate_predictions(strat_name, y_val, yp_v, ypr_v, tr_i, inf_i, classes=NOVA_CLASSES, feature_regime="raw_text_val")
        imb_rows.append(r_i)
    results_to_dataframe(imb_rows).to_csv(results_dir / "imbalance_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # 4-Way Provenance Comparison:
    # raw_text_packaging vs strict_packaging vs packaging_plus_category vs extended_metadata
    # ------------------------------------------------------------------
    print("\n--- 4-Way Provenance Regime Comparison (Val & Untouched Test) ---", flush=True)
    regime_val_rows = [r for r in val_results if r["model"] in ("LightGBM", "XGBoost", "Logistic Regression (No PCA)", "Ensemble (Soft-Voting)")]
    regime_test_rows = [r for r in test_results if r["model"] in ("LightGBM", "XGBoost", "Logistic Regression (No PCA)", "Ensemble (Soft-Voting)")]

    for regime in ("strict_packaging", "packaging_plus_category", "extended_metadata"):
        ext_r = PackagingFeatureExtractor(feature_mode=regime, as_dataframe=False)
        X_tr_r = ext_r.fit_transform(train_raw)
        X_va_r = ext_r.transform(val_raw)
        X_te_r = ext_r.transform(test_raw)

        lgbm_r = LGBMClassifier(**best_lgbm_cfg, random_state=seed, n_jobs=-1, verbose=-1)
        yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(lgbm_r, X_tr_r, y_train, X_va_r, X_te_r)
        regime_val_rows.append(evaluate_predictions(f"LightGBM ({regime})", y_val, yvp, yvpr, tr_t, vi, classes=NOVA_CLASSES, feature_regime=regime))
        rt_lgb = evaluate_predictions(f"LightGBM ({regime})", y_test, ytp, ytpr, tr_t, ti, classes=NOVA_CLASSES, feature_regime=regime)
        regime_test_rows.append(rt_lgb)
        save_model_artifacts(rt_lgb, cm_dir, classes=NOVA_CLASSES)
        print(f"[Regime {regime} | LightGBM] ValMF1={regime_val_rows[-1]['macro_f1']:.4f} | TestMF1={rt_lgb['macro_f1']:.4f}", flush=True)

        if regime == "strict_packaging":
            joblib.dump(lgbm_r, best_dir / "best_strict_off_parsed_model.joblib")
            joblib.dump(ext_r, best_dir / "strict_feature_extractor.joblib")
        elif regime == "extended_metadata":
            joblib.dump(lgbm_r, best_dir / "best_extended_model.joblib")
            joblib.dump(ext_r, best_dir / "extended_feature_extractor.joblib")

        xgb_r = XGBClassifier(
            n_estimators=best_xgb_cfg["n_estimators"],
            max_depth=best_xgb_cfg["max_depth"],
            learning_rate=best_xgb_cfg["learning_rate"],
            subsample=best_xgb_cfg["subsample"],
            colsample_bytree=best_xgb_cfg["colsample_bytree"],
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
        yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(xgb_r, X_tr_r, y_train, X_va_r, X_te_r, zero_indexed=True, sample_weight=sw_xgb)
        regime_val_rows.append(evaluate_predictions(f"XGBoost ({regime})", y_val, yvp, yvpr, tr_t, vi, classes=NOVA_CLASSES, feature_regime=regime))
        regime_test_rows.append(evaluate_predictions(f"XGBoost ({regime})", y_test, ytp, ytpr, tr_t, ti, classes=NOVA_CLASSES, feature_regime=regime))

        lr_r = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg))])
        yvp, yvpr, ytp, ytpr, tr_t, vi, ti = _fit_and_eval_split(lr_r, X_tr_r, y_train, X_va_r, X_te_r)
        regime_val_rows.append(evaluate_predictions(f"LogReg ({regime})", y_val, yvp, yvpr, tr_t, vi, classes=NOVA_CLASSES, feature_regime=regime))
        regime_test_rows.append(evaluate_predictions(f"LogReg ({regime})", y_test, ytp, ytpr, tr_t, ti, classes=NOVA_CLASSES, feature_regime=regime))

    results_to_dataframe(regime_val_rows).to_csv(results_dir / "regime_validation_comparison.csv", index=False)
    results_to_dataframe(regime_test_rows).to_csv(results_dir / "regime_comparison.csv", index=False)

    # Complete-Ingredients Subgroup on Untouched Test
    has_ing_mask = test_raw["has_ingredients_text"].to_numpy() == 1
    yp_sub = np.asarray(best_estimator.predict(X_test[has_ing_mask])).ravel().astype(int)
    ypr_sub = np.asarray(best_estimator.predict_proba(X_test[has_ing_mask]), dtype=float)
    if "xgb" in best_name.lower():
        yp_sub = yp_sub + 1
    sub_raw = evaluate_predictions(
        f"{best_name} (Complete-Ingredients Subgroup, raw_text)",
        y_test[has_ing_mask],
        yp_sub,
        ypr_sub,
        0.0,
        0.0,
        classes=NOVA_CLASSES,
        feature_regime="raw_text_complete_ingredients",
    )

    # ------------------------------------------------------------------
    # Full-Scale (754k Train / 215k Test) Verification
    # ------------------------------------------------------------------
    print("\n--- Full-Scale (754k Train / 215k Untouched Test) Verification ---", flush=True)
    train_full_df = pd.read_parquet(processed_dir / "train_full.parquet")
    test_full_df = pd.read_parquet(processed_dir / "test_full.parquet")
    y_train_full = train_full_df["nova_group"].to_numpy(dtype=np.int64)
    y_test_full = test_full_df["nova_group"].to_numpy(dtype=np.int64)

    full_results = []
    for full_mode in ("raw_text_packaging", "strict_packaging", "extended_metadata"):
        full_ext = PackagingFeatureExtractor(feature_mode=full_mode, as_dataframe=False)
        X_tr_f = full_ext.fit_transform(train_full_df)
        X_te_f = full_ext.transform(test_full_df)

        full_lgbm = LGBMClassifier(**best_lgbm_cfg, random_state=seed, n_jobs=-1, verbose=-1)
        t0 = time.perf_counter()
        full_lgbm.fit(X_tr_f, y_train_full)
        tr_f = time.perf_counter() - t0
        t1 = time.perf_counter()
        yp_f = np.asarray(full_lgbm.predict(X_te_f)).ravel().astype(int)
        ypr_f = np.asarray(full_lgbm.predict_proba(X_te_f), dtype=float)
        inf_f = time.perf_counter() - t1

        res_f = evaluate_predictions(
            f"LightGBM (Full 1.08M, {full_mode})",
            y_test_full,
            yp_f,
            ypr_f,
            tr_f,
            inf_f,
            classes=NOVA_CLASSES,
            feature_regime=full_mode,
        )
        save_model_artifacts(res_f, cm_dir, classes=NOVA_CLASSES)
        full_results.append(res_f)
        print(f"[Full 1.08M | {full_mode}] Acc={res_f['accuracy']:.4f} | MacroF1={res_f['macro_f1']:.4f} | Train={tr_f:.2f}s", flush=True)

        if full_mode == "raw_text_packaging":
            joblib.dump(full_lgbm, best_dir / "best_full_1m_raw_text_model.joblib")
            joblib.dump(full_ext, best_dir / "full_raw_text_feature_extractor.joblib")
            plot_confusion_matrix(
                res_f["confusion_matrix"],
                "LightGBM (Full 1.08M, raw_text_packaging)",
                cm_dir / "best_model_full_1m_cm.png",
            )

    full_metrics_df = results_to_dataframe(test_results + full_results + [sub_raw])
    full_metrics_df.to_csv(results_dir / "metrics_with_full_scale.csv", index=False)

    # Old (Pre-Audit + Round 1 Exploratory) vs Round 2 Validation-Selected Untouched Test Comparison
    r_strict = [r for r in regime_test_rows if r["model"] == "LightGBM (strict_packaging)"][0]
    r_cat = [r for r in regime_test_rows if r["model"] == "LightGBM (packaging_plus_category)"][0]
    r_ext = [r for r in regime_test_rows if r["model"] == "LightGBM (extended_metadata)"][0]
    old_vs_new = [
        {"version": "Pre-Audit Original (356 feats, 80/20)", "model": "LightGBM", "accuracy": 0.9588, "macro_f1": 0.9518, "notes": "Exploratory: HTML span tags, OFF parser flags, en:nutriscore, pre-CV fit"},
        {"version": "Round-1 Audited Exploratory (195 feats, 70/10/20)", "model": "LightGBM", "accuracy": 0.9384, "macro_f1": 0.9113, "notes": "Exploratory: best model selected on round-1 test split; used OFF additives_tags"},
        {"version": "Round-2 Raw-Text Packaging (278 feats, Val-Selected)", "model": best_name, "accuracy": float(best_test_row["accuracy"]), "macro_f1": float(best_test_row["macro_f1"]), "notes": "Fresh untouched test; 100% raw text/nutrition, zero OFF parser tags"},
        {"version": "Round-2 Strict Packaging (+OFF additives_tags, 289 feats)", "model": "LightGBM", "accuracy": float(r_strict["accuracy"]), "macro_f1": float(r_strict["macro_f1"]), "notes": "Fresh untouched test; adds OFF-parsed E-number tags"},
        {"version": "Round-2 Packaging+Category (373 feats)", "model": "LightGBM", "accuracy": float(r_cat["accuracy"]), "macro_f1": float(r_cat["macro_f1"]), "notes": "Fresh untouched test; adds clean categories & countries"},
        {"version": "Round-2 Extended Metadata (439 feats)", "model": "LightGBM", "accuracy": float(r_ext["accuracy"]), "macro_f1": float(r_ext["macro_f1"]), "notes": "Fresh untouched test; adds clean name/brand/labels/lang"},
        {"version": "Round-2 Full 1.08M Raw-Text Packaging", "model": "LightGBM", "accuracy": float(full_results[0]["accuracy"]), "macro_f1": float(full_results[0]["macro_f1"]), "notes": "754k train / 215k fresh untouched test"},
        {"version": "Round-2 Full 1.08M Strict Packaging (+additives_tags)", "model": "LightGBM", "accuracy": float(full_results[1]["accuracy"]), "macro_f1": float(full_results[1]["macro_f1"]), "notes": "754k train / 215k fresh untouched test"},
        {"version": "Round-2 Full 1.08M Extended Metadata", "model": "LightGBM", "accuracy": float(full_results[2]["accuracy"]), "macro_f1": float(full_results[2]["macro_f1"]), "notes": "754k train / 215k fresh untouched test"},
    ]
    pd.DataFrame(old_vs_new).to_csv(results_dir / "old_vs_corrected_comparison.csv", index=False)

    # Model efficiency table
    eff_rows = []
    for m_name, m_obj in trained_models.items():
        tmp_p = best_dir / f"_tmp_{_slug(m_name)}.joblib"
        joblib.dump(m_obj, tmp_p)
        size_mb = round(tmp_p.stat().st_size / (1024 * 1024), 3)
        tmp_p.unlink(missing_ok=True)
        r_match = [r for r in test_results if r["model"] == m_name][0]
        eff_rows.append(
            {
                "model": m_name,
                "n_features": len(raw_feature_names),
                "macro_f1": r_match["macro_f1"],
                "accuracy": r_match["accuracy"],
                "brier_score": r_match["brier_score"],
                "train_time_sec": r_match["train_time_sec"],
                "inference_time_sec": r_match["inference_time_sec"],
                "model_size_mb": size_mb,
            }
        )
    pd.DataFrame(eff_rows).sort_values("macro_f1", ascending=False).to_csv(results_dir / "model_efficiency.csv", index=False)

    with open(best_dir / "best_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_benchmark_model": best_name,
                "selection_criterion": "Highest validation Macro F1 on val_bench (10,000 rows)",
                "primary_feature_regime": "raw_text_packaging",
                "val_macro_f1": float(best_val_row["macro_f1"]),
                "best_benchmark_macro_f1": float(best_test_row["macro_f1"]),
                "best_benchmark_accuracy": float(best_test_row["accuracy"]),
                "best_benchmark_brier_score": float(best_test_row["brier_score"]),
                "strict_off_parsed_macro_f1": float(r_strict["macro_f1"]),
                "packaging_plus_category_macro_f1": float(r_cat["macro_f1"]),
                "extended_benchmark_macro_f1": float(r_ext["macro_f1"]),
                "complete_ingredients_subgroup_macro_f1": float(sub_raw["macro_f1"]),
                "full_scale_raw_text_macro_f1": float(full_results[0]["macro_f1"]),
                "full_scale_raw_text_accuracy": float(full_results[0]["accuracy"]),
                "full_scale_strict_macro_f1": float(full_results[1]["macro_f1"]),
                "full_scale_strict_accuracy": float(full_results[1]["accuracy"]),
                "full_scale_extended_macro_f1": float(full_results[2]["macro_f1"]),
                "full_scale_extended_accuracy": float(full_results[2]["accuracy"]),
                "full_scale_train_rows": int(len(train_full_df)),
                "full_scale_test_rows": int(len(test_full_df)),
                "random_seed": seed,
                "feature_names_raw_text": raw_feature_names,
            },
            f,
            indent=2,
        )

    with open(results_dir / "tuning_details.json", "w", encoding="utf-8") as f:
        json.dump(tuning_log, f, indent=2, default=str)

    return full_metrics_df
