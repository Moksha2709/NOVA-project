"""Stages 5-7 (Audited & Corrected): Fold-wise leak-free CV, Strict vs Extended regimes, imbalance, calibration, and full-scale verification."""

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
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe, save_model_artifacts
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


def _prepare_cv_folds(
    train_df: pd.DataFrame,
    feature_mode: str = "strict_packaging",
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
            w_bal = compute_sample_weight("balanced", y_fit)
            sw = np.sqrt(w_bal)
        if sw is not None:
            est.fit(X_tr, y_fit, sample_weight=sw)
        else:
            est.fit(X_tr, y_fit)
        preds = np.asarray(est.predict(X_va)).ravel().astype(int)
        if zero_indexed:
            preds = preds + 1
        scores.append(float(f1_score(y_va, preds, labels=NOVA_CLASSES, average="macro", zero_division=0)))
    return float(np.mean(scores)), float(np.std(scores))


def _time_fit_predict(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    zero_indexed: bool = False,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit estimator and time both training and inference (predict + predict_proba)."""
    y_tr = y_train - 1 if zero_indexed else y_train

    t0 = time.perf_counter()
    if sample_weight is not None:
        estimator.fit(X_train, y_tr, sample_weight=sample_weight)
    else:
        estimator.fit(X_train, y_tr)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = estimator.predict(X_test)
    y_proba = estimator.predict_proba(X_test)
    infer_time = time.perf_counter() - t1

    y_pred = np.asarray(y_pred).ravel().astype(int)
    if zero_indexed:
        y_pred = y_pred + 1
    return y_pred, np.asarray(y_proba, dtype=float), train_time, infer_time


def _tune_decision_tree_cv(
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    plots_dir: Path,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tune Decision Tree depth, split criteria, min_samples, and pruning inside leak-free CV."""
    depths = [8, 12, 16, 22, 28]
    depth_scores = []
    for d in depths:
        mean_sc, std_sc = _cv_macro_f1(
            folds,
            lambda d=d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, min_samples_split=40, random_state=seed),
        )
        depth_scores.append({"max_depth": d, "cv_macro_f1_mean": mean_sc, "cv_macro_f1_std": std_sc})
    best_depth = max(depth_scores, key=lambda x: x["cv_macro_f1_mean"])["max_depth"]

    grid = list(
        ParameterGrid(
            {
                "criterion": ["gini", "entropy"],
                "min_samples_split": [10, 40],
                "min_samples_leaf": [10, 25],
                "ccp_alpha": [0.0, 1e-5, 5e-5, 1e-4, 3e-4, 1e-3],
                "class_weight": [None, "balanced"],
            }
        )
    )
    # Evaluate focused grid cleanly: sweep ccp_alpha x class_weight first, then criterion & split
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
                    {
                        "criterion": crit,
                        "min_samples_split": mss,
                        "min_samples_leaf": msl,
                        "cv_macro_f1_mean": mean_sc,
                    }
                )
    best_struct = max(struct_scores, key=lambda x: x["cv_macro_f1_mean"])

    # Plot depth & pruning curves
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
    """Fit StandardScaler + PCA strictly on training data and plot explained variance."""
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
        f"PCA Explained Variance Analysis ({X_train.shape[1]} Strict Packaging Features)",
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


def _plot_roc_pr_and_calibration(
    y_test: np.ndarray,
    proba_dict: dict[str, np.ndarray],
    plots_dir: Path,
) -> dict[str, Any]:
    """Generate OVR ROC curves, NOVA-4 Precision-Recall curves, and Reliability/Calibration curves."""
    y_bin = label_binarize(y_test, classes=NOVA_CLASSES)

    # 1. ROC & PR curves (comparing top model vs LR vs DT)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#e76f51", "#2a9d8f", "#264653", "#f4a261", "#457b9d"]
    for (mname, y_p), col in zip(proba_dict.items(), colors):
        # Macro-average ROC curve across 4 classes
        fpr_grid = np.linspace(0, 1, 200)
        mean_tpr = np.zeros_like(fpr_grid)
        for c_idx in range(4):
            fpr, tpr, _ = roc_curve(y_bin[:, c_idx], y_p[:, c_idx])
            mean_tpr += np.interp(fpr_grid, fpr, tpr)
        mean_tpr /= 4.0
        macro_auc = auc(fpr_grid, mean_tpr)
        axes[0].plot(fpr_grid, mean_tpr, label=f"{mname} (Macro AUC={macro_auc:.4f})", color=col, linewidth=2)

        # NOVA 4 Precision-Recall curve
        prec, rec, _ = precision_recall_curve(y_bin[:, 3], y_p[:, 3])
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, label=f"{mname} (NOVA4 PR-AUC={pr_auc:.4f})", color=col, linewidth=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Macro-Averaged One-vs-Rest ROC Curves", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("NOVA 4 (Ultra-Processed) Precision-Recall Curves", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(plots_dir / "16_roc_pr_curves.png", dpi=200)
    plt.close(fig)

    # 2. Calibration curve & confidence histogram for top model
    top_name = next(iter(proba_dict))
    top_proba = proba_dict[top_name]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cls_colors = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    for idx, cls in enumerate(NOVA_CLASSES):
        prob_true, prob_pred = calibration_curve(y_bin[:, idx], top_proba[:, idx], n_bins=10, strategy="uniform")
        axes[0].plot(prob_pred, prob_true, marker="o", label=f"NOVA {cls}", color=cls_colors[idx], linewidth=1.8)
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[0].set_title(f"Reliability / Calibration Curves — {top_name}", fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Fraction of Positives")
    axes[0].legend(loc="upper left", fontsize=8.5)

    preds = np.argmax(top_proba, axis=1) + 1
    max_conf = np.max(top_proba, axis=1)
    correct_mask = preds == y_test
    axes[1].hist(max_conf[correct_mask], bins=25, alpha=0.65, density=True, label="Correct Predictions", color="#2a9d8f")
    axes[1].hist(max_conf[~correct_mask], bins=25, alpha=0.65, density=True, label="Misclassified", color="#e76f51")
    axes[1].set_title(f"Prediction Confidence Distribution — {top_name}", fontweight="bold")
    axes[1].set_xlabel("Max Predicted Class Probability")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "17_calibration_confidence.png", dpi=200)
    plt.close(fig)

    return {
        "calibration_model": top_name,
        "mean_conf_correct": float(max_conf[correct_mask].mean()),
        "mean_conf_errors": float(max_conf[~correct_mask].mean()),
    }


def run_benchmark_suite(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = 42,
) -> pd.DataFrame:
    """Execute leak-free Stages 5-7 benchmark across Strict Packaging, Imbalance, Extended Metadata, and 1.08M Full Scale."""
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

    print("Building leak-free 3-fold StratifiedGroupKFold CV transforms (strict_packaging)...", flush=True)
    strict_folds = _prepare_cv_folds(train_raw, feature_mode="strict_packaging", n_splits=3, seed=seed)

    # Fit strict_packaging extractor on full train_bench ONLY for final train -> test refit after CV
    strict_ext = PackagingFeatureExtractor(feature_mode="strict_packaging", as_dataframe=True)
    X_train_df = strict_ext.fit_transform(train_raw)
    X_val_df = strict_ext.transform(val_raw)
    X_test_df = strict_ext.transform(test_raw)
    strict_feature_names = list(X_train_df.columns)

    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_val = X_val_df.to_numpy(dtype=np.float32)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    all_results: list[dict[str, Any]] = []
    tuning_log: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}
    test_probas: dict[str, np.ndarray] = {}

    def _record(
        model_name: str,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None,
        tr_t: float,
        inf_t: float,
        regime: str = "strict_packaging",
        save_to_primary: bool = True,
        y_true_eval: np.ndarray | None = None,
    ) -> dict[str, Any]:
        yt = y_test if y_true_eval is None else y_true_eval
        res = evaluate_predictions(
            model_name, yt, y_pred, y_proba, tr_t, inf_t, classes=NOVA_CLASSES, feature_regime=regime
        )
        save_model_artifacts(res, cm_dir, classes=NOVA_CLASSES)
        plot_confusion_matrix(res["confusion_matrix"], model_name, cm_dir / f"{_slug(model_name)}_cm.png")
        if save_to_primary:
            all_results.append(res)
            results_to_dataframe(all_results).to_csv(results_dir / "metrics.csv", index=False)
        print(
            f"[{regime} | {model_name}] Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | "
            f"WeightedF1={res['weighted_f1']:.4f} | AUC={res['roc_auc_ovr_macro']:.4f} | "
            f"Brier={res['brier_score']:.4f} | Train={tr_t:.2f}s | Inf={inf_t:.3f}s",
            flush=True,
        )
        return res

    # 1. Majority-Class Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(dummy, X_train, y_train, X_test)
    _record("Majority Baseline", y_pred, y_proba, tr_t, inf_t)

    # 2. Tuned Decision Tree (fold-wise CV)
    dt_params, dt_info = _tune_decision_tree_cv(strict_folds, plots_dir, seed=seed)
    tuning_log["decision_tree"] = dt_info
    dt_clf = DecisionTreeClassifier(**dt_params, random_state=seed)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(dt_clf, X_train, y_train, X_test)
    _record("Decision Tree (Tuned)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Decision Tree (Tuned)"] = dt_clf
    test_probas["Decision Tree (Tuned)"] = y_proba

    # 3. Tuned Random Forest (fold-wise CV)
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
        m_sc, _ = _cv_macro_f1(strict_folds, lambda cfg=cfg: RandomForestClassifier(**cfg, random_state=seed, n_jobs=-1))
        if m_sc > best_rf_cv:
            best_rf_cv = m_sc
            best_rf_cfg = cfg
    assert best_rf_cfg is not None
    tuning_log["random_forest"] = {"best_params": best_rf_cfg, "best_cv_macro_f1": best_rf_cv}
    rf_best = RandomForestClassifier(**best_rf_cfg, random_state=seed, n_jobs=-1)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(rf_best, X_train, y_train, X_test)
    _record("Random Forest (Tuned)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Random Forest (Tuned)"] = rf_best
    test_probas["Random Forest (Tuned)"] = y_proba

    # 4. PCA Explained Variance & Controlled Pipeline Comparison (Logistic Regression No PCA vs PCA)
    pca_info = _run_pca_explained_variance(X_train, plots_dir, seed=seed)
    lr_candidates = [{"C": 0.2, "class_weight": "balanced"}, {"C": 1.0, "class_weight": "balanced"}, {"C": 1.0, "class_weight": None}]
    best_lr_cfg, best_lr_cv = None, -1.0
    for cfg in lr_candidates:
        m_sc, _ = _cv_macro_f1(
            strict_folds,
            lambda cfg=cfg: Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, random_state=seed, **cfg))]
            ),
        )
        if m_sc > best_lr_cv:
            best_lr_cv = m_sc
            best_lr_cfg = cfg
    assert best_lr_cfg is not None
    pca_cv_sc, _ = _cv_macro_f1(
        strict_folds,
        lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)),
                ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg)),
            ]
        ),
    )
    tuning_log["pca_analysis"] = {
        **pca_info,
        "lr_best_params": best_lr_cfg,
        "lr_no_pca_cv_macro_f1": best_lr_cv,
        "lr_with_pca_cv_macro_f1": pca_cv_sc,
    }

    lr_no_pca = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg))])
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(lr_no_pca, X_train, y_train, X_test)
    _record("Logistic Regression (No PCA)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Logistic Regression (No PCA)"] = lr_no_pca
    test_probas["Logistic Regression (No PCA)"] = y_proba

    lr_with_pca = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)),
            ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg)),
        ]
    )
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(lr_with_pca, X_train, y_train, X_test)
    _record("PCA (95% Var) + Logistic Regression", y_pred, y_proba, tr_t, inf_t)
    trained_models["PCA (95% Var) + Logistic Regression"] = lr_with_pca

    # 5a. AdaBoost (fold-wise CV)
    ada_candidates = [
        {"max_depth": 2, "n_estimators": 80, "learning_rate": 0.5},
        {"max_depth": 3, "n_estimators": 140, "learning_rate": 0.5},
        {"max_depth": 3, "n_estimators": 140, "learning_rate": 1.0},
    ]
    best_ada_cfg, best_ada_cv = None, -1.0
    for cfg in ada_candidates:
        m_sc, _ = _cv_macro_f1(
            strict_folds,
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
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(ada_best, X_train, y_train, X_test)
    _record("AdaBoost", y_pred, y_proba, tr_t, inf_t)
    trained_models["AdaBoost"] = ada_best

    # 5b. Gradient Boosting (sklearn) (fold-wise CV)
    gb_candidates = [
        {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "max_features": "sqrt"},
        {"n_estimators": 120, "max_depth": 5, "learning_rate": 0.1, "max_features": 0.3},
        {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.08, "max_features": 0.3},
    ]
    best_gb_cfg, best_gb_cv = None, -1.0
    for cfg in gb_candidates:
        m_sc, _ = _cv_macro_f1(
            strict_folds,
            lambda cfg=cfg: GradientBoostingClassifier(**cfg, subsample=0.8, random_state=seed),
        )
        if m_sc > best_gb_cv:
            best_gb_cv = m_sc
            best_gb_cfg = cfg
    assert best_gb_cfg is not None
    tuning_log["gradient_boosting_sklearn"] = {"best_params": best_gb_cfg, "best_cv_macro_f1": best_gb_cv}
    gb_best = GradientBoostingClassifier(**best_gb_cfg, subsample=0.8, random_state=seed)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(gb_best, X_train, y_train, X_test)
    _record("Gradient Boosting (sklearn)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Gradient Boosting (sklearn)"] = gb_best

    # 5c. XGBoost (fold-wise CV)
    xgb_candidates = [
        {"n_estimators": 350, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "weight_mode": None},
        {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.8, "weight_mode": None},
        {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.8, "weight_mode": "sqrt_balanced"},
        {"n_estimators": 400, "max_depth": 7, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.8, "weight_mode": "balanced"},
    ]
    best_xgb_cfg, best_xgb_cv = None, -1.0
    for cfg in xgb_candidates:
        m_sc, _ = _cv_macro_f1(
            strict_folds,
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
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(xgb_best, X_train, y_train, X_test, zero_indexed=True, sample_weight=sw_xgb)
    _record("XGBoost", y_pred, y_proba, tr_t, inf_t)
    trained_models["XGBoost"] = xgb_best
    test_probas["XGBoost"] = y_proba

    # 5d. LightGBM (fold-wise CV)
    lgbm_candidates = [
        {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85, "class_weight": None},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9, "class_weight": None},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9, "class_weight": "balanced"},
        {"n_estimators": 500, "num_leaves": 63, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "class_weight": "balanced"},
    ]
    best_lgbm_cfg, best_lgbm_cv = None, -1.0
    for cfg in lgbm_candidates:
        m_sc, _ = _cv_macro_f1(
            strict_folds,
            lambda cfg=cfg: LGBMClassifier(**cfg, random_state=seed, n_jobs=-1, verbose=-1),
        )
        if m_sc > best_lgbm_cv:
            best_lgbm_cv = m_sc
            best_lgbm_cfg = cfg
    assert best_lgbm_cfg is not None
    tuning_log["lightgbm"] = {"best_params": best_lgbm_cfg, "best_cv_macro_f1": best_lgbm_cv}
    lgbm_best = LGBMClassifier(**best_lgbm_cfg, random_state=seed, n_jobs=-1, verbose=-1)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(lgbm_best, X_train, y_train, X_test)
    _record("LightGBM", y_pred, y_proba, tr_t, inf_t)
    trained_models["LightGBM"] = lgbm_best
    test_probas["LightGBM"] = y_proba

    # 5e. CatBoost (fold-wise CV)
    cb_candidates = [
        {"iterations": 600, "depth": 6, "learning_rate": 0.1, "auto_class_weights": None},
        {"iterations": 700, "depth": 7, "learning_rate": 0.08, "auto_class_weights": "Balanced"},
        {"iterations": 800, "depth": 8, "learning_rate": 0.08, "auto_class_weights": None},
    ]
    best_cb_cfg, best_cb_cv = None, -1.0
    for cfg in cb_candidates:
        m_sc, _ = _cv_macro_f1(
            strict_folds,
            lambda cfg=cfg: CatBoostClassifier(**cfg, loss_function="MultiClass", random_seed=seed, thread_count=-1, verbose=0),
        )
        if m_sc > best_cb_cv:
            best_cb_cv = m_sc
            best_cb_cfg = cfg
    assert best_cb_cfg is not None
    tuning_log["catboost"] = {"best_params": best_cb_cfg, "best_cv_macro_f1": best_cb_cv}
    cb_best = CatBoostClassifier(**best_cb_cfg, loss_function="MultiClass", random_seed=seed, thread_count=-1, verbose=0)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(cb_best, X_train, y_train, X_test)
    _record("CatBoost", y_pred, y_proba, tr_t, inf_t)
    trained_models["CatBoost"] = cb_best
    test_probas["CatBoost"] = y_proba

    # Primary strict_packaging results & best model
    metrics_df = results_to_dataframe(all_results)
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    plot_model_benchmark(metrics_df, plots_dir / "10_model_benchmark_comparison.png")

    best_row = metrics_df.iloc[0]
    best_name = str(best_row["model"])
    best_estimator = trained_models[best_name]
    joblib.dump(best_estimator, best_dir / "best_benchmark_model.joblib")
    joblib.dump(strict_ext, best_dir / "strict_feature_extractor.joblib")

    # Order probas so top model comes first for calibration plot
    ordered_probas = {best_name: test_probas[best_name]}
    for k, v in test_probas.items():
        if k != best_name and k in ("LightGBM", "XGBoost", "Random Forest (Tuned)", "Logistic Regression (No PCA)", "Decision Tree (Tuned)"):
            ordered_probas[k] = v
    calib_info = _plot_roc_pr_and_calibration(y_test, ordered_probas, plots_dir)
    tuning_log["calibration"] = calib_info

    # ------------------------------------------------------------------
    # Phase 7: Class Imbalance Strategy Comparison on val_bench (10k)
    # ------------------------------------------------------------------
    print("\n--- Running Class Imbalance Strategy Comparison (Evaluated on Val Split) ---", flush=True)
    imb_rows = []
    lgbm_base_params = {k: v for k, v in best_lgbm_cfg.items() if k != "class_weight"}
    # 1. Unweighted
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
            cap_n4 = min(len(idx_n4), 2 * int((y_train == 3).sum()))
            keep_n4 = rng_u.choice(idx_n4, size=cap_n4, replace=False)
            keep_all = np.concatenate([idx_other, keep_n4])
            rng_u.shuffle(keep_all)
            X_imb, y_imb = X_train[keep_all], y_train[keep_all]
        sw_imb = np.sqrt(compute_sample_weight("balanced", y_imb)) if sw_mode == "sqrt_balanced" else None
        clf_i = LGBMClassifier(**lgbm_base_params, class_weight=cw, random_state=seed, n_jobs=-1, verbose=-1)
        yp_v, ypr_v, tr_i, inf_i = _time_fit_predict(clf_i, X_imb, y_imb, X_val, sample_weight=sw_imb)
        r_i = evaluate_predictions(strat_name, y_val, yp_v, ypr_v, tr_i, inf_i, classes=NOVA_CLASSES, feature_regime="strict_packaging_val")
        imb_rows.append(r_i)
        print(f"[Imbalance Val | {strat_name}] MacroF1={r_i['macro_f1']:.4f} | NOVA2-F1={r_i['f1_nova_2']:.4f} | NOVA3-F1={r_i['f1_nova_3']:.4f}", flush=True)
    results_to_dataframe(imb_rows).to_csv(results_dir / "imbalance_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # Phase 3 & 11A: Strict Packaging vs Packaging+Category vs Extended Metadata
    # ------------------------------------------------------------------
    print("\n--- Comparing Strict Packaging vs Packaging+Category vs Extended Metadata ---", flush=True)
    regime_rows = [r for r in all_results if r["model"] in ("LightGBM", "XGBoost", "Logistic Regression (No PCA)")]
    extended_lgbm_model = None
    extended_ext = None

    for regime in ("packaging_plus_category", "extended_metadata"):
        ext_r = PackagingFeatureExtractor(feature_mode=regime, as_dataframe=True)
        X_tr_r = ext_r.fit_transform(train_raw).to_numpy(dtype=np.float32)
        X_te_r = ext_r.transform(test_raw).to_numpy(dtype=np.float32)

        lgbm_r = LGBMClassifier(**best_lgbm_cfg, random_state=seed, n_jobs=-1, verbose=-1)
        yp, ypr, tr_t, inf_t = _time_fit_predict(lgbm_r, X_tr_r, y_train, X_te_r)
        r_lgb = _record(f"LightGBM ({regime})", yp, ypr, tr_t, inf_t, regime=regime, save_to_primary=False)
        regime_rows.append(r_lgb)
        if regime == "extended_metadata":
            extended_lgbm_model = lgbm_r
            extended_ext = ext_r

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
        yp, ypr, tr_t, inf_t = _time_fit_predict(xgb_r, X_tr_r, y_train, X_te_r, zero_indexed=True, sample_weight=sw_xgb)
        r_xgb = _record(f"XGBoost ({regime})", yp, ypr, tr_t, inf_t, regime=regime, save_to_primary=False)
        regime_rows.append(r_xgb)

        lr_r = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, random_state=seed, **best_lr_cfg))])
        yp, ypr, tr_t, inf_t = _time_fit_predict(lr_r, X_tr_r, y_train, X_te_r)
        r_lr = _record(f"LogReg ({regime})", yp, ypr, tr_t, inf_t, regime=regime, save_to_primary=False)
        regime_rows.append(r_lr)

    results_to_dataframe(regime_rows).to_csv(results_dir / "regime_comparison.csv", index=False)

    if extended_lgbm_model is not None and extended_ext is not None:
        joblib.dump(extended_lgbm_model, best_dir / "best_extended_model.joblib")
        joblib.dump(extended_ext, best_dir / "extended_feature_extractor.joblib")

    # Complete-Ingredients Subgroup Evaluation (eliminates missing-ingredients NOVA-2 annotation shortcut)
    has_ing_mask = test_raw["has_ingredients_text"].to_numpy() == 1
    yp_strict_ing = best_estimator.predict(X_test[has_ing_mask])
    ypr_strict_ing = best_estimator.predict_proba(X_test[has_ing_mask])
    if "xgb" in best_name.lower():
        yp_strict_ing = np.asarray(yp_strict_ing).ravel().astype(int) + 1
    sub_strict = evaluate_predictions(
        f"{best_name} (Complete-Ingredients Subgroup, Strict)",
        y_test[has_ing_mask],
        np.asarray(yp_strict_ing).ravel().astype(int),
        ypr_strict_ing,
        0.0,
        0.0,
        classes=NOVA_CLASSES,
        feature_regime="strict_packaging_complete_ingredients",
    )

    # ------------------------------------------------------------------
    # Full-Scale (1.08M Products) Verification for BOTH Strict & Extended
    # ------------------------------------------------------------------
    print("\n--- Running Full-Scale (754k Train / 215k Test) Verification ---", flush=True)
    train_full_df = pd.read_parquet(processed_dir / "train_full.parquet")
    test_full_df = pd.read_parquet(processed_dir / "test_full.parquet")
    y_train_full = train_full_df["nova_group"].to_numpy(dtype=np.int64)
    y_test_full = test_full_df["nova_group"].to_numpy(dtype=np.int64)

    full_results = []
    for full_mode in ("strict_packaging", "extended_metadata"):
        full_ext = PackagingFeatureExtractor(feature_mode=full_mode, as_dataframe=False)
        X_tr_f = full_ext.fit_transform(train_full_df)
        X_te_f = full_ext.transform(test_full_df)

        full_lgbm = LGBMClassifier(**best_lgbm_cfg, random_state=seed, n_jobs=-1, verbose=-1)
        yp_f, ypr_f, tr_f, inf_f = _time_fit_predict(full_lgbm, X_tr_f, y_train_full, X_te_f)
        res_f = _record(
            f"LightGBM (Full 1.08M, {full_mode})",
            yp_f,
            ypr_f,
            tr_f,
            inf_f,
            regime=full_mode,
            save_to_primary=False,
            y_true_eval=y_test_full,
        )
        full_results.append(res_f)
        if full_mode == "strict_packaging":
            joblib.dump(full_lgbm, best_dir / "best_full_1m_strict_model.joblib")
            joblib.dump(full_ext, best_dir / "full_strict_feature_extractor.joblib")
            plot_confusion_matrix(
                res_f["confusion_matrix"],
                "LightGBM (Full 1.08M, strict_packaging)",
                cm_dir / "best_model_full_1m_cm.png",
            )

    full_metrics_df = results_to_dataframe(all_results + full_results + [sub_strict])
    full_metrics_df.to_csv(results_dir / "metrics_with_full_scale.csv", index=False)

    # Save Old (pre-audit) vs Corrected Comparison table
    old_vs_new = [
        {"version": "Pre-Audit Original (Leaked 356 feats, 80/20)", "model": "LightGBM", "accuracy": 0.9588, "macro_f1": 0.9518, "notes": "Included HTML span tags, OFF parser flags, en:nutriscore, brands/names, pre-CV fitting"},
        {"version": "Pre-Audit Original (Full 1.08M)", "model": "LightGBM", "accuracy": 0.9648, "macro_f1": 0.9608, "notes": "Same pre-audit leaked feature extractor on 863k/215k"},
        {"version": "Corrected Strict Packaging (195 feats, 70/10/20)", "model": best_name, "accuracy": float(best_row["accuracy"]), "macro_f1": float(best_row["macro_f1"]), "notes": "Fold-wise CV, HTML stripped, zero DB/brand/category/name shortcuts"},
        {"version": "Corrected Extended Metadata (345 feats, 70/10/20)", "model": "LightGBM", "accuracy": float([r for r in regime_rows if r['model']=='LightGBM (extended_metadata)'][0]['accuracy']), "macro_f1": float([r for r in regime_rows if r['model']=='LightGBM (extended_metadata)'][0]['macro_f1']), "notes": "Clean extended metadata (no HTML/DB/nutriscore leakage)"},
        {"version": "Corrected Full 1.08M Strict Packaging", "model": "LightGBM", "accuracy": float(full_results[0]["accuracy"]), "macro_f1": float(full_results[0]["macro_f1"]), "notes": "754k train / 215k test strict packaging"},
        {"version": "Corrected Full 1.08M Extended Metadata", "model": "LightGBM", "accuracy": float(full_results[1]["accuracy"]), "macro_f1": float(full_results[1]["macro_f1"]), "notes": "754k train / 215k test clean extended metadata"},
    ]
    pd.DataFrame(old_vs_new).to_csv(results_dir / "old_vs_corrected_comparison.csv", index=False)

    # Efficiency summary (Phase 11D)
    eff_rows = []
    for m_name, m_obj in trained_models.items():
        tmp_p = best_dir / f"_tmp_{_slug(m_name)}.joblib"
        joblib.dump(m_obj, tmp_p)
        size_mb = tmp_p.stat().st_size / (1024 * 1024)
        tmp_p.unlink(missing_ok=True)
        r_match = [r for r in all_results if r["model"] == m_name][0]
        eff_rows.append(
            {
                "model": m_name,
                "n_features": len(strict_feature_names),
                "macro_f1": r_match["macro_f1"],
                "train_time_sec": r_match["train_time_sec"],
                "inference_time_sec": r_match["inference_time_sec"],
                "model_size_mb": round(size_mb, 3),
            }
        )
    pd.DataFrame(eff_rows).sort_values("macro_f1", ascending=False).to_csv(results_dir / "model_efficiency.csv", index=False)

    with open(best_dir / "best_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_benchmark_model": best_name,
                "primary_feature_regime": "strict_packaging",
                "best_benchmark_macro_f1": float(best_row["macro_f1"]),
                "best_benchmark_accuracy": float(best_row["accuracy"]),
                "best_benchmark_brier_score": float(best_row["brier_score"]),
                "complete_ingredients_subgroup_macro_f1": float(sub_strict["macro_f1"]),
                "full_scale_strict_macro_f1": float(full_results[0]["macro_f1"]),
                "full_scale_strict_accuracy": float(full_results[0]["accuracy"]),
                "full_scale_extended_macro_f1": float(full_results[1]["macro_f1"]),
                "full_scale_extended_accuracy": float(full_results[1]["accuracy"]),
                "full_scale_train_rows": int(len(train_full_df)),
                "full_scale_test_rows": int(len(test_full_df)),
                "feature_names_strict": strict_feature_names,
            },
            f,
            indent=2,
        )

    with open(results_dir / "tuning_details.json", "w", encoding="utf-8") as f:
        json.dump(tuning_log, f, indent=2, default=str)

    return full_metrics_df
