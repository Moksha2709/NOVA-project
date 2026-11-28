"""Stages 5-7: Baseline, tuning, model benchmarking, PCA analysis, and full-scale verification."""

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
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
    )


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


def _tune_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    plots_dir: Path,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sweep max_depth and ccp_alpha to justify tree complexity and pruning choices."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    depths = [6, 10, 14, 18, 24, 32]
    depth_scores = []
    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=seed)
        sc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        depth_scores.append({"max_depth": d, "cv_macro_f1_mean": float(sc.mean()), "cv_macro_f1_std": float(sc.std())})

    best_depth = max(depth_scores, key=lambda x: x["cv_macro_f1_mean"])["max_depth"]

    alphas = [0.0, 1e-5, 5e-5, 1e-4, 3e-4, 1e-3]
    alpha_scores = []
    for a in alphas:
        for cw in [None, "balanced"]:
            clf = DecisionTreeClassifier(
                max_depth=best_depth,
                min_samples_leaf=20,
                ccp_alpha=a,
                class_weight=cw,
                random_state=seed,
            )
            sc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
            alpha_scores.append(
                {
                    "ccp_alpha": a,
                    "class_weight": str(cw),
                    "cv_macro_f1_mean": float(sc.mean()),
                    "cv_macro_f1_std": float(sc.std()),
                }
            )

    best_prune = max(alpha_scores, key=lambda x: x["cv_macro_f1_mean"])
    best_cw = None if best_prune["class_weight"] == "None" else "balanced"

    # Plot depth and pruning curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        [r["max_depth"] for r in depth_scores],
        [r["cv_macro_f1_mean"] for r in depth_scores],
        marker="o",
        color="#264653",
        linewidth=2,
    )
    axes[0].axvline(best_depth, color="#e76f51", linestyle="--", label=f"Selected depth={best_depth}")
    axes[0].set_title("Decision Tree: Max Depth vs 3-Fold CV Macro F1", fontweight="bold")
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
        "min_samples_leaf": 20,
        "ccp_alpha": best_prune["ccp_alpha"],
        "class_weight": best_cw,
    }
    return best_params, {"depth_sweep": depth_scores, "pruning_sweep": alpha_scores, "best_params": best_params}


def _run_pca_explained_variance(
    X_train: np.ndarray,
    plots_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit StandardScaler + full PCA on X_train to quantify explained variance and plot scree curve."""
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
        f"PCA Explained Variance Analysis ({X_train.shape[1]} Standardized Features)",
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


def run_benchmark_suite(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = 42,
) -> pd.DataFrame:
    """Execute Stages 5-7 across all required benchmark models and full-scale verification."""
    results_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = results_dir / "confusion_matrices"
    plots_dir = results_dir / "plots"
    best_dir = results_dir / "best_model"
    cm_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    X_train_df = pd.read_parquet(processed_dir / "X_train_bench.parquet")
    X_test_df = pd.read_parquet(processed_dir / "X_test_bench.parquet")
    y_train = np.load(processed_dir / "y_train_bench.npy")
    y_test = np.load(processed_dir / "y_test_bench.npy")

    feature_names = list(X_train_df.columns)
    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    all_results: list[dict[str, Any]] = []
    tuning_log: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}

    def _record(model_name: str, y_pred: np.ndarray, y_proba: np.ndarray | None, tr_t: float, inf_t: float) -> None:
        res = evaluate_predictions(model_name, y_test, y_pred, y_proba, tr_t, inf_t, classes=NOVA_CLASSES)
        all_results.append(res)
        save_model_artifacts(res, cm_dir, classes=NOVA_CLASSES)
        plot_confusion_matrix(res["confusion_matrix"], model_name, cm_dir / f"{_slug(model_name)}_cm.png")
        df_now = results_to_dataframe(all_results)
        df_now.to_csv(results_dir / "metrics.csv", index=False)
        print(
            f"[{model_name}] Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | "
            f"WeightedF1={res['weighted_f1']:.4f} | AUC={res['roc_auc_ovr_macro']:.4f} | "
            f"Train={tr_t:.2f}s | Inf={inf_t:.3f}s",
            flush=True,
        )

    # 1. Majority-Class Baseline (Stage 5)
    dummy = DummyClassifier(strategy="most_frequent")
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(dummy, X_train, y_train, X_test)
    _record("Majority Baseline", y_pred, y_proba, tr_t, inf_t)

    # 2. Tuned Decision Tree
    dt_params, dt_info = _tune_decision_tree(X_train, y_train, plots_dir, seed=seed)
    tuning_log["decision_tree"] = dt_info
    dt_clf = DecisionTreeClassifier(**dt_params, random_state=seed)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(dt_clf, X_train, y_train, X_test)
    _record("Decision Tree (Tuned)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Decision Tree (Tuned)"] = dt_clf

    # 3. Tuned Random Forest
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=-1),
        param_distributions={
            "n_estimators": [150, 250],
            "max_depth": [20, 30, None],
            "max_features": ["sqrt", 0.2],
            "min_samples_leaf": [2, 5],
            "class_weight": [None, "balanced_subsample"],
        },
        n_iter=6,
        scoring="f1_macro",
        cv=cv,
        random_state=seed,
        n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    tuning_log["random_forest"] = {
        "best_params": rf_search.best_params_,
        "best_cv_macro_f1": float(rf_search.best_score_),
    }
    rf_best = RandomForestClassifier(**rf_search.best_params_, random_state=seed, n_jobs=-1)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(rf_best, X_train, y_train, X_test)
    _record("Random Forest (Tuned)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Random Forest (Tuned)"] = rf_best

    # 4. PCA Explained Variance & Classifier Comparison (Logistic Regression with vs without PCA)
    pca_info = _run_pca_explained_variance(X_train, plots_dir, seed=seed)
    tuning_log["pca_analysis"] = pca_info

    lr_no_pca = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=600, C=1.0, class_weight="balanced", random_state=seed)),
        ]
    )
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(lr_no_pca, X_train, y_train, X_test)
    _record("Logistic Regression (No PCA)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Logistic Regression (No PCA)"] = lr_no_pca

    lr_with_pca = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)),
            ("clf", LogisticRegression(max_iter=600, C=1.0, class_weight="balanced", random_state=seed)),
        ]
    )
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(lr_with_pca, X_train, y_train, X_test)
    _record("PCA (95% Var) + Logistic Regression", y_pred, y_proba, tr_t, inf_t)
    trained_models["PCA (95% Var) + Logistic Regression"] = lr_with_pca

    # 5a. AdaBoost
    ada_search = RandomizedSearchCV(
        AdaBoostClassifier(random_state=seed),
        param_distributions={
            "estimator": [
                DecisionTreeClassifier(max_depth=2, random_state=seed),
                DecisionTreeClassifier(max_depth=3, random_state=seed),
            ],
            "n_estimators": [80, 140],
            "learning_rate": [0.5, 1.0],
        },
        n_iter=4,
        scoring="f1_macro",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
    )
    ada_search.fit(X_train, y_train)
    tuning_log["adaboost"] = {
        "best_params": {k: str(v) for k, v in ada_search.best_params_.items()},
        "best_cv_macro_f1": float(ada_search.best_score_),
    }
    ada_best = AdaBoostClassifier(**ada_search.best_params_, random_state=seed)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(ada_best, X_train, y_train, X_test)
    _record("AdaBoost", y_pred, y_proba, tr_t, inf_t)
    trained_models["AdaBoost"] = ada_best

    # 5b. Gradient Boosting (scikit-learn)
    gb_search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=seed, subsample=0.8),
        param_distributions={
            "n_estimators": [100, 150],
            "max_depth": [3, 5],
            "learning_rate": [0.08, 0.12],
            "max_features": ["sqrt", 0.3],
        },
        n_iter=4,
        scoring="f1_macro",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
    )
    gb_search.fit(X_train, y_train)
    tuning_log["gradient_boosting_sklearn"] = {
        "best_params": gb_search.best_params_,
        "best_cv_macro_f1": float(gb_search.best_score_),
    }
    gb_best = GradientBoostingClassifier(**gb_search.best_params_, subsample=0.8, random_state=seed)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(gb_best, X_train, y_train, X_test)
    _record("Gradient Boosting (sklearn)", y_pred, y_proba, tr_t, inf_t)
    trained_models["Gradient Boosting (sklearn)"] = gb_best

    # 5c. XGBoost (tune with/without balanced sample weights for Macro F1)
    y_train_0 = y_train - 1
    bal_weights = compute_sample_weight("balanced", y_train_0)
    xgb_candidates = [
        {"n_estimators": 350, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "weighted": False},
        {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.8, "weighted": False},
        {"n_estimators": 400, "max_depth": 7, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.8, "weighted": True},
    ]
    best_xgb_cfg, best_xgb_cv = None, -1.0
    for cfg in xgb_candidates:
        folds_scores = []
        for tr_i, va_i in cv.split(X_train, y_train_0):
            clf_tmp = XGBClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                subsample=cfg["subsample"],
                colsample_bytree=cfg["colsample_bytree"],
                tree_method="hist",
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=-1,
            )
            sw_tr = bal_weights[tr_i] if cfg["weighted"] else None
            clf_tmp.fit(X_train[tr_i], y_train_0[tr_i], sample_weight=sw_tr)
            preds_va = clf_tmp.predict(X_train[va_i]) + 1
            from sklearn.metrics import f1_score
            folds_scores.append(f1_score(y_train[va_i], preds_va, average="macro"))
        mean_sc = float(np.mean(folds_scores))
        if mean_sc > best_xgb_cv:
            best_xgb_cv = mean_sc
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
    sw_xgb = bal_weights if best_xgb_cfg["weighted"] else None
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(
        xgb_best, X_train, y_train, X_test, zero_indexed=True, sample_weight=sw_xgb
    )
    _record("XGBoost", y_pred, y_proba, tr_t, inf_t)
    trained_models["XGBoost"] = xgb_best

    # 5d. LightGBM
    lgbm_search = RandomizedSearchCV(
        LGBMClassifier(random_state=seed, n_jobs=-1, verbose=-1),
        param_distributions={
            "n_estimators": [300, 500],
            "num_leaves": [31, 63, 127],
            "learning_rate": [0.06, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "class_weight": [None, "balanced"],
        },
        n_iter=6,
        scoring="f1_macro",
        cv=cv,
        random_state=seed,
        n_jobs=1,
    )
    lgbm_search.fit(X_train, y_train)
    tuning_log["lightgbm"] = {
        "best_params": lgbm_search.best_params_,
        "best_cv_macro_f1": float(lgbm_search.best_score_),
    }
    lgbm_best = LGBMClassifier(**lgbm_search.best_params_, random_state=seed, n_jobs=-1, verbose=-1)
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(lgbm_best, X_train, y_train, X_test)
    _record("LightGBM", y_pred, y_proba, tr_t, inf_t)
    trained_models["LightGBM"] = lgbm_best

    # 5e. CatBoost
    cb_candidates = [
        {"iterations": 600, "depth": 6, "learning_rate": 0.1, "auto_class_weights": None},
        {"iterations": 700, "depth": 7, "learning_rate": 0.08, "auto_class_weights": "Balanced"},
        {"iterations": 800, "depth": 8, "learning_rate": 0.08, "auto_class_weights": None},
    ]
    best_cb_cfg, best_cb_cv = None, -1.0
    from sklearn.metrics import f1_score
    for cfg in cb_candidates:
        folds_scores = []
        for tr_i, va_i in cv.split(X_train, y_train):
            cb_tmp = CatBoostClassifier(
                **cfg,
                loss_function="MultiClass",
                random_seed=seed,
                thread_count=-1,
                verbose=0,
            )
            cb_tmp.fit(X_train[tr_i], y_train[tr_i])
            preds_va = cb_tmp.predict(X_train[va_i]).ravel().astype(int)
            folds_scores.append(f1_score(y_train[va_i], preds_va, average="macro"))
        mean_sc = float(np.mean(folds_scores))
        if mean_sc > best_cb_cv:
            best_cb_cv = mean_sc
            best_cb_cfg = cfg

    assert best_cb_cfg is not None
    tuning_log["catboost"] = {"best_params": best_cb_cfg, "best_cv_macro_f1": best_cb_cv}
    cb_best = CatBoostClassifier(
        **best_cb_cfg,
        loss_function="MultiClass",
        random_seed=seed,
        thread_count=-1,
        verbose=0,
    )
    y_pred, y_proba, tr_t, inf_t = _time_fit_predict(cb_best, X_train, y_train, X_test)
    _record("CatBoost", y_pred, y_proba, tr_t, inf_t)
    trained_models["CatBoost"] = cb_best

    # Save best benchmark model & summary plot
    metrics_df = results_to_dataframe(all_results)
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    plot_model_benchmark(metrics_df, plots_dir / "10_model_benchmark_comparison.png")

    best_row = metrics_df.iloc[0]
    best_name = str(best_row["model"])
    best_estimator = trained_models[best_name]
    joblib.dump(best_estimator, best_dir / "best_benchmark_model.joblib")

    # Full-scale verification (train best scalable model class on ALL 863,187 train / 215,797 test rows)
    print("\n--- Running Full-Scale (1.08M Products) Verification with Top Model ---", flush=True)
    train_full_df = pd.read_parquet(processed_dir / "train_full.parquet")
    test_full_df = pd.read_parquet(processed_dir / "test_full.parquet")
    full_extractor = PackagingFeatureExtractor()
    full_extractor.fit(train_full_df)
    X_train_full = full_extractor.transform(train_full_df).to_numpy(dtype=np.float32)
    X_test_full = full_extractor.transform(test_full_df).to_numpy(dtype=np.float32)
    y_train_full = train_full_df["nova_group"].to_numpy(dtype=np.int64)
    y_test_full = test_full_df["nova_group"].to_numpy(dtype=np.int64)

    # Instantiate fresh clone of best model config (fallback to LightGBM if non-boosting won)
    if best_name == "LightGBM":
        full_model = LGBMClassifier(**lgbm_search.best_params_, random_state=seed, n_jobs=-1, verbose=-1)
        full_zero_idx = False
        full_sw = None
    elif best_name == "XGBoost":
        full_model = XGBClassifier(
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
        full_zero_idx = True
        full_sw = compute_sample_weight("balanced", y_train_full - 1) if best_xgb_cfg["weighted"] else None
    else:
        full_model = CatBoostClassifier(
            **best_cb_cfg,
            loss_function="MultiClass",
            random_seed=seed,
            thread_count=-1,
            verbose=0,
        )
        full_zero_idx = False
        full_sw = None

    y_pred_full, y_proba_full, tr_t_full, inf_t_full = _time_fit_predict(
        full_model, X_train_full, y_train_full, X_test_full, zero_indexed=full_zero_idx, sample_weight=full_sw
    )
    full_res = evaluate_predictions(
        f"{best_name} (Full 1.08M Split)",
        y_test_full,
        y_pred_full,
        y_proba_full,
        tr_t_full,
        inf_t_full,
        classes=NOVA_CLASSES,
    )
    save_model_artifacts(full_res, cm_dir, classes=NOVA_CLASSES)
    plot_confusion_matrix(
        full_res["confusion_matrix"],
        f"{best_name} (Full 1.08M Split)",
        cm_dir / "best_model_full_1m_cm.png",
    )
    joblib.dump(full_model, best_dir / "best_full_1m_model.joblib")
    joblib.dump(full_extractor, best_dir / "full_feature_extractor.joblib")

    full_metrics_df = results_to_dataframe(all_results + [full_res])
    full_metrics_df.to_csv(results_dir / "metrics_with_full_scale.csv", index=False)

    with open(best_dir / "best_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_benchmark_model": best_name,
                "best_benchmark_macro_f1": float(best_row["macro_f1"]),
                "best_benchmark_accuracy": float(best_row["accuracy"]),
                "full_scale_macro_f1": float(full_res["macro_f1"]),
                "full_scale_accuracy": float(full_res["accuracy"]),
                "full_scale_train_rows": int(len(train_full_df)),
                "full_scale_test_rows": int(len(test_full_df)),
                "feature_names": feature_names,
            },
            f,
            indent=2,
        )

    with open(results_dir / "tuning_details.json", "w", encoding="utf-8") as f:
        json.dump(tuning_log, f, indent=2, default=str)

    return full_metrics_df
