"""Stage 8: Extra Analysis & Visualization (Information Recovery, Ablation, SHAP, 2D Projection, Error & NOVA-4 Analysis)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.evaluation import NOVA_CLASSES

sns.set_theme(style="whitegrid", context="notebook")

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def _eval_modality(
    name: str,
    cols: list[str],
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test: np.ndarray,
    lgbm_params: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    clf = LGBMClassifier(**lgbm_params, random_state=seed, n_jobs=-1, verbose=-1)
    X_tr = X_train_df[cols].to_numpy(dtype=np.float32)
    X_te = X_test_df[cols].to_numpy(dtype=np.float32)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)

    # NOVA 4 binary metrics (index 3 corresponds to class 4)
    y_true_n4 = (y_test == 4).astype(int)
    y_pred_n4 = (y_pred == 4).astype(int)
    p_n4 = y_proba[:, 3]

    return {
        "experiment": name,
        "n_features": len(cols),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=NOVA_CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, labels=NOVA_CLASSES, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_test, y_proba, labels=NOVA_CLASSES, multi_class="ovr", average="macro")),
        "nova4_precision": float(precision_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_recall": float(recall_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_f1": float(f1_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_pr_auc": float(average_precision_score(y_true_n4, p_n4)),
    }


def run_extra_analysis(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all four Stage 8 analyses and generate publication-ready plots."""
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    X_train_df = pd.read_parquet(processed_dir / "X_train_bench.parquet")
    X_test_df = pd.read_parquet(processed_dir / "X_test_bench.parquet")
    y_train = np.load(processed_dir / "y_train_bench.npy")
    y_test = np.load(processed_dir / "y_test_bench.npy")
    test_raw_df = pd.read_parquet(processed_dir / "test_bench.parquet")

    with open(processed_dir / "feature_groups.json", "r", encoding="utf-8") as f:
        feature_groups: dict[str, list[str]] = json.load(f)

    # Consistent LightGBM config for controlled feature-group ablation
    with open(results_dir / "tuning_details.json", "r", encoding="utf-8") as f:
        tuning_details = json.load(f)
    lgbm_params = tuning_details.get("lightgbm", {}).get(
        "best_params",
        {"n_estimators": 300, "num_leaves": 63, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8},
    )

    # ------------------------------------------------------------------
    # Analysis 1 & 4: Information Recovery (E1-E9) & Leave-One-Out Ablation
    # ------------------------------------------------------------------
    all_cols = list(X_train_df.columns)
    exp_specs = [
        ("E1: Nutrition Only", feature_groups["nutrition"]),
        ("E2: Categories Only", feature_groups["categories"]),
        ("E3: Ingredients Only", feature_groups["ingredients"]),
        ("E4: Additives Only", feature_groups["additives"]),
        ("E5: Metadata Only", feature_groups["metadata"]),
        ("E6: Ingredients + Additives", feature_groups["ingredients"] + feature_groups["additives"]),
        (
            "E7: Ingredients + Additives + Categories",
            feature_groups["ingredients"] + feature_groups["additives"] + feature_groups["categories"],
        ),
        ("E8: Nutrition + Categories (No Text)", feature_groups["nutrition"] + feature_groups["categories"]),
        ("E9: All Features", all_cols),
        ("Ablation: Minus Ingredients", [c for c in all_cols if c not in set(feature_groups["ingredients"])]),
        ("Ablation: Minus Additives", [c for c in all_cols if c not in set(feature_groups["additives"])]),
        ("Ablation: Minus Nutrition", [c for c in all_cols if c not in set(feature_groups["nutrition"])]),
        ("Ablation: Minus Categories", [c for c in all_cols if c not in set(feature_groups["categories"])]),
        ("Ablation: Minus Metadata", [c for c in all_cols if c not in set(feature_groups["metadata"])]),
    ]

    ablation_rows = []
    for name, cols in exp_specs:
        res = _eval_modality(name, cols, X_train_df, y_train, X_test_df, y_test, lgbm_params, seed=seed)
        ablation_rows.append(res)
        print(f"[{name}] MacroF1={res['macro_f1']:.4f} | NOVA4-F1={res['nova4_f1']:.4f}", flush=True)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_dir / "ablation_results.csv", index=False)

    # Plot Information Recovery & Ablation
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    rec_df = ablation_df[ablation_df["experiment"].str.startswith("E")].sort_values("macro_f1")
    axes[0].barh(rec_df["experiment"], rec_df["macro_f1"], color="#2a9d8f", edgecolor="black", linewidth=0.5)
    for i, val in enumerate(rec_df["macro_f1"]):
        axes[0].text(val + 0.008, i, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("Test Macro F1")
    axes[0].set_title("Information Recovery by Packaging Modality", fontsize=12, fontweight="bold")

    abl_df = ablation_df[
        ablation_df["experiment"].isin(["E9: All Features"]) | ablation_df["experiment"].str.startswith("Ablation:")
    ].copy()
    full_f1 = float(abl_df.loc[abl_df["experiment"] == "E9: All Features", "macro_f1"].iloc[0])
    abl_df["delta_macro_f1"] = abl_df["macro_f1"] - full_f1
    abl_only = abl_df[abl_df["experiment"].str.startswith("Ablation:")].sort_values("delta_macro_f1")
    colors = ["#e76f51" if v < 0 else "#2a9d8f" for v in abl_only["delta_macro_f1"]]
    axes[1].barh(abl_only["experiment"], abl_only["delta_macro_f1"], color=colors, edgecolor="black", linewidth=0.5)
    axes[1].axvline(0, color="black", linewidth=1)
    for i, val in enumerate(abl_only["delta_macro_f1"]):
        axes[1].text(val - 0.001 if val < 0 else val + 0.001, i, f"{val:+.4f}", va="center", ha="right" if val < 0 else "left", fontsize=8.5, fontweight="bold")
    axes[1].set_xlabel("Change in Macro F1 vs Full Model")
    axes[1].set_title(f"Leave-One-Group-Out Ablation (Full Macro F1 = {full_f1:.4f})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "11_information_recovery_and_ablation.png", dpi=200)
    plt.close(fig)

    # Plot NOVA 4 recovery specifically across modalities
    n4_df = ablation_df[ablation_df["experiment"].str.startswith("E")].sort_values("nova4_f1")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(n4_df))
    ax.barh(y_pos - 0.18, n4_df["nova4_precision"], height=0.35, label="NOVA 4 Precision", color="#457b9d")
    ax.barh(y_pos + 0.18, n4_df["nova4_recall"], height=0.35, label="NOVA 4 Recall", color="#e76f51")
    ax.plot(n4_df["nova4_f1"], y_pos, "o-", color="#1d3557", label="NOVA 4 F1", linewidth=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(n4_df["experiment"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title("NOVA 4 (Ultra-Processed) Detection Recovery Across Feature Modalities", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "15_nova4_recovery_by_modality.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Analysis 2: Feature Importance, SHAP & Error Analysis
    # ------------------------------------------------------------------
    best_model = joblib.load(results_dir / "best_model" / "best_benchmark_model.joblib")
    with open(results_dir / "best_model" / "best_model_metadata.json", "r", encoding="utf-8") as f:
        best_meta = json.load(f)
    best_name = best_meta["best_benchmark_model"]

    X_test_np = X_test_df.to_numpy(dtype=np.float32)

    # Feature importance plot
    if hasattr(best_model, "feature_importances_"):
        importances = np.asarray(best_model.feature_importances_, dtype=float)
        imp_df = pd.DataFrame({"feature": all_cols, "importance": importances}).sort_values(
            "importance", ascending=False
        )
        imp_df.to_csv(results_dir / "best_model_feature_importance.csv", index=False)

        top25 = imp_df.head(25).sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 7.5))
        ax.barh(top25["feature"], top25["importance"], color="#264653", edgecolor="black", linewidth=0.4)
        ax.set_title(f"Top 25 Most Important Features — {best_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Model Feature Importance")
        plt.tight_layout()
        plt.savefig(plots_dir / "12_top_feature_importance.png", dpi=200)
        plt.close(fig)

    # SHAP analysis on 1,500 stratified test samples
    rng = np.random.default_rng(seed)
    shap_indices = []
    for cls in NOVA_CLASSES:
        cls_idx = np.where(y_test == cls)[0]
        take = min(375, len(cls_idx))
        shap_indices.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    shap_indices = np.array(shap_indices)
    X_shap = X_test_df.iloc[shap_indices]

    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_shap.to_numpy(dtype=np.float32))
    # Handle list of arrays vs 3D array (n_samples, n_features, n_classes)
    if isinstance(shap_values, list):
        shap_n4 = np.asarray(shap_values[3])
        mean_abs_per_class = np.stack([np.abs(np.asarray(sv)).mean(axis=0) for sv in shap_values], axis=1)
    else:
        sv_arr = np.asarray(shap_values)
        if sv_arr.ndim == 3:
            shap_n4 = sv_arr[:, :, 3]
            mean_abs_per_class = np.abs(sv_arr).mean(axis=0)
        else:
            shap_n4 = sv_arr
            mean_abs_per_class = np.abs(sv_arr)[:, None]

    # Plot mean |SHAP| stacked bar across NOVA 1-4 (top 20 features)
    shap_imp_df = pd.DataFrame(
        mean_abs_per_class,
        index=all_cols,
        columns=["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"],
    )
    shap_imp_df["total_mean_abs_shap"] = shap_imp_df.sum(axis=1)
    shap_top20 = shap_imp_df.sort_values("total_mean_abs_shap", ascending=False).head(20)
    shap_top20.to_csv(results_dir / "shap_top20_features.csv")

    fig, ax = plt.subplots(figsize=(10, 7))
    shap_top20.drop(columns=["total_mean_abs_shap"]).iloc[::-1].plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
        edgecolor="black",
        linewidth=0.3,
    )
    ax.set_title(f"SHAP Mean |Impact| by NOVA Class (Top 20 Features — {best_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value| (log-odds / margin impact)")
    plt.tight_layout()
    plt.savefig(plots_dir / "13_shap_summary_by_class.png", dpi=200)
    plt.close(fig)

    # Beeswarm plot specifically for NOVA 4 (Ultra-Processed)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_n4, X_shap, max_display=18, show=False)
    plt.title(f"SHAP Directional Impact on NOVA 4 (Ultra-Processed) — {best_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "13b_shap_nova4_beeswarm.png", dpi=200)
    plt.close()

    # Error analysis
    is_xgb = "xgb" in best_name.lower()
    raw_pred = np.asarray(best_model.predict(X_test_np)).ravel().astype(int)
    y_pred_best = raw_pred + 1 if is_xgb else raw_pred
    y_proba_best = np.asarray(best_model.predict_proba(X_test_np), dtype=float)
    pred_conf = y_proba_best.max(axis=1)

    err_mask = y_pred_best != y_test
    err_df = test_raw_df.loc[err_mask, ["code", "product_name", "ingredients_text", "additives_n", "ingredients_n", "categories_tags"]].copy()
    err_df["true_nova"] = y_test[err_mask]
    err_df["pred_nova"] = y_pred_best[err_mask]
    err_df["pred_confidence"] = pred_conf[err_mask]
    err_df["n_categories"] = err_df["categories_tags"].apply(lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0)
    err_df = err_df.drop(columns=["categories_tags"]).sort_values("pred_confidence", ascending=False)
    err_df.head(100).to_csv(results_dir / "sample_misclassified_products.csv", index=False)

    confusion_pairs = (
        pd.DataFrame({"true": y_test[err_mask], "pred": y_pred_best[err_mask]})
        .value_counts()
        .reset_index(name="count")
    )
    error_summary = {
        "best_model": best_name,
        "total_test_samples": int(len(y_test)),
        "total_errors": int(err_mask.sum()),
        "error_rate_pct": round(float(100.0 * err_mask.mean()), 2),
        "mean_confidence_correct": round(float(pred_conf[~err_mask].mean()), 4),
        "mean_confidence_errors": round(float(pred_conf[err_mask].mean()), 4),
        "missing_ingredients_pct_correct": round(float(100.0 * (test_raw_df.loc[~err_mask, "has_ingredients_text"] == 0).mean()), 2),
        "missing_ingredients_pct_errors": round(float(100.0 * (test_raw_df.loc[err_mask, "has_ingredients_text"] == 0).mean()), 2),
        "top_confusion_pairs": confusion_pairs.head(8).to_dict(orient="records"),
    }
    with open(results_dir / "error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(error_summary, f, indent=2)

    # ------------------------------------------------------------------
    # Analysis 3: 2D Class Separation (PCA & t-SNE)
    # ------------------------------------------------------------------
    vis_idx = []
    for cls in NOVA_CLASSES:
        cls_idx = np.where(y_test == cls)[0]
        take = min(1000, len(cls_idx))
        vis_idx.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    vis_idx = np.array(vis_idx)
    X_vis = StandardScaler().fit_transform(X_test_np[vis_idx])
    y_vis = y_test[vis_idx]

    pca_2d = PCA(n_components=2, random_state=seed)
    Z_pca = pca_2d.fit_transform(X_vis)

    X_pca50 = PCA(n_components=50, random_state=seed).fit_transform(X_vis)
    Z_tsne = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=seed).fit_transform(
        X_pca50
    )

    palette = {1: "#2a9d8f", 2: "#e9c46a", 3: "#f4a261", 4: "#e76f51"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for cls in NOVA_CLASSES:
        m = y_vis == cls
        axes[0].scatter(Z_pca[m, 0], Z_pca[m, 1], s=10, alpha=0.5, color=palette[cls], label=f"NOVA {cls}")
        axes[1].scatter(Z_tsne[m, 0], Z_tsne[m, 1], s=10, alpha=0.5, color=palette[cls], label=f"NOVA {cls}")

    axes[0].set_title(
        f"2D PCA Projection (Var: {pca_2d.explained_variance_ratio_.sum()*100:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(markerscale=2)

    axes[1].set_title("2D t-SNE Projection (from Top 50 PCs, 4,000 Balanced Samples)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend(markerscale=2)

    plt.tight_layout()
    plt.savefig(plots_dir / "14_2d_class_separation_pca_tsne.png", dpi=200)
    plt.close(fig)

    return {
        "ablation_experiments": len(ablation_df),
        "error_summary": error_summary,
        "pca_2d_explained_var_pct": round(float(pca_2d.explained_variance_ratio_.sum() * 100), 2),
    }
