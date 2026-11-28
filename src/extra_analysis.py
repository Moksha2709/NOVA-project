"""Stage 8 (Second-Round Audited): Modality Recovery (Fixed vs Val-Tuned), Ablation, SHAP, Error Analysis, Out-of-Sample 2D & Robustness."""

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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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
from src.feature_engineering import PackagingFeatureExtractor

sns.set_theme(style="whitegrid", context="notebook")

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def _eval_modality_fixed(
    name: str,
    active_groups: tuple[str, ...],
    train_raw: pd.DataFrame,
    y_train: np.ndarray,
    test_raw: pd.DataFrame,
    y_test: np.ndarray,
    lgbm_params: dict[str, Any],
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a modality using a fixed LightGBM configuration (controlled architecture comparison)."""
    ext = PackagingFeatureExtractor(active_groups=active_groups, as_dataframe=False)
    X_tr = ext.fit_transform(train_raw)
    X_te = ext.transform(test_raw)

    clf = LGBMClassifier(**lgbm_params, random_state=seed, n_jobs=-1, verbose=-1)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)

    y_true_n4 = (y_test == 4).astype(int)
    y_pred_n4 = (y_pred == 4).astype(int)

    return {
        "experiment": name,
        "protocol": "fixed_config",
        "n_features": int(X_tr.shape[1]),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=NOVA_CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, labels=NOVA_CLASSES, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_test, y_proba, labels=NOVA_CLASSES, multi_class="ovr", average="macro")),
        "nova4_precision": float(precision_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_recall": float(recall_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_f1": float(f1_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_pr_auc": float(average_precision_score(y_true_n4, y_proba[:, 3])),
    }


def _eval_modality_val_tuned(
    name: str,
    active_groups: tuple[str, ...],
    train_raw: pd.DataFrame,
    y_train: np.ndarray,
    val_raw: pd.DataFrame,
    y_val: np.ndarray,
    test_raw: pd.DataFrame,
    y_test: np.ndarray,
    seed: int = 2026,
) -> dict[str, Any]:
    """Tune LightGBM capacity per modality strictly on val_bench before evaluating once on test_bench."""
    ext = PackagingFeatureExtractor(active_groups=active_groups, as_dataframe=False)
    X_tr = ext.fit_transform(train_raw)
    X_va = ext.transform(val_raw)
    X_te = ext.transform(test_raw)

    candidates = [
        {"n_estimators": 250, "num_leaves": 31, "min_child_samples": 40, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
        {"n_estimators": 400, "num_leaves": 63, "min_child_samples": 20, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
        {"n_estimators": 500, "num_leaves": 127, "min_child_samples": 20, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.9},
    ]
    best_cfg, best_val_f1 = None, -1.0
    for cfg in candidates:
        clf_c = LGBMClassifier(**cfg, random_state=seed, n_jobs=-1, verbose=-1)
        clf_c.fit(X_tr, y_train)
        pv = clf_c.predict(X_va)
        f1v = float(f1_score(y_val, pv, labels=NOVA_CLASSES, average="macro", zero_division=0))
        if f1v > best_val_f1:
            best_val_f1 = f1v
            best_cfg = cfg

    assert best_cfg is not None
    clf = LGBMClassifier(**best_cfg, random_state=seed, n_jobs=-1, verbose=-1)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)

    y_true_n4 = (y_test == 4).astype(int)
    y_pred_n4 = (y_pred == 4).astype(int)
    return {
        "experiment": name,
        "protocol": f"val_tuned (leaves={best_cfg['num_leaves']}, est={best_cfg['n_estimators']})",
        "n_features": int(X_tr.shape[1]),
        "val_macro_f1": best_val_f1,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=NOVA_CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, labels=NOVA_CLASSES, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_test, y_proba, labels=NOVA_CLASSES, multi_class="ovr", average="macro")),
        "nova4_precision": float(precision_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_recall": float(recall_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_f1": float(f1_score(y_true_n4, y_pred_n4, zero_division=0)),
        "nova4_pr_auc": float(average_precision_score(y_true_n4, y_proba[:, 3])),
    }


def _subgroup_robustness(
    test_raw: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_raw: np.ndarray,
    y_pred_ext: np.ndarray,
    train_brands: set[str],
) -> pd.DataFrame:
    rows = []

    def _add_sub(group_type: str, label: str, mask: np.ndarray) -> None:
        n = int(mask.sum())
        if n < 50:
            return
        yt = y_test[mask]
        present = sorted(np.unique(yt).tolist())
        rows.append(
            {
                "dimension": group_type,
                "subgroup": label,
                "n_samples": n,
                "raw_text_accuracy": float(accuracy_score(yt, y_pred_raw[mask])),
                "raw_text_macro_f1": float(f1_score(yt, y_pred_raw[mask], labels=present, average="macro", zero_division=0)),
                "extended_accuracy": float(accuracy_score(yt, y_pred_ext[mask])),
                "extended_macro_f1": float(f1_score(yt, y_pred_ext[mask], labels=present, average="macro", zero_division=0)),
            }
        )

    for lang in ["en", "fr", "de", "es", "it"]:
        _add_sub("Language", lang, (test_raw["lang"] == lang).to_numpy())
    _add_sub("Language", "other_languages", (~test_raw["lang"].isin(["en", "fr", "de", "es", "it"])).to_numpy())

    for ctag in ["en:united-states", "en:france", "en:germany", "en:spain", "en:united-kingdom"]:
        c_mask = test_raw["countries_tags"].apply(lambda x: ctag in x if isinstance(x, (list, np.ndarray)) else False).to_numpy()
        _add_sub("Country", ctag.replace("en:", ""), c_mask)

    has_ing = (test_raw["has_ingredients_text"] == 1).to_numpy()
    _add_sub("Ingredient_Presence", "has_ingredients_text=1", has_ing)
    _add_sub("Ingredient_Presence", "has_ingredients_text=0", ~has_ing)

    has_brand = (test_raw["brands_clean"] != "").to_numpy()
    seen_brand = test_raw["brands_clean"].isin(train_brands).to_numpy() & has_brand
    unseen_brand = (~test_raw["brands_clean"].isin(train_brands)).to_numpy() & has_brand
    _add_sub("Brand_Generalization", "seen_brand_in_train", seen_brand)
    _add_sub("Brand_Generalization", "unseen_brand", unseen_brand)

    return pd.DataFrame(rows)


def run_extra_analysis(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Second-Round audited Stage 8 extra analysis."""
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_parquet(processed_dir / "train_bench.parquet")
    val_raw = pd.read_parquet(processed_dir / "val_bench.parquet")
    test_raw = pd.read_parquet(processed_dir / "test_bench.parquet")
    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_raw["nova_group"].to_numpy(dtype=np.int64)

    with open(results_dir / "tuning_details.json", "r", encoding="utf-8") as f:
        tuning_details = json.load(f)
    lgbm_params = tuning_details.get("lightgbm", {}).get(
        "best_params",
        {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
    )

    # 1. Fixed-Config Controlled Modality Recovery & Leave-One-Out Ablation
    exp_specs = [
        ("E1: Nutrition Only (Raw)", ("nutrition",)),
        ("E2: Categories Only (OFF)", ("categories",)),
        ("E3: Ingredients Only (Raw Text)", ("ingredients",)),
        ("E4: Raw-Text Additive Rules Only", ("raw_text_additives",)),
        ("E5: OFF-Parsed Additives Only", ("additives",)),
        ("E6: Metadata Only", ("metadata",)),
        ("E7: Raw Ingredients + Raw Additive Rules", ("ingredients", "raw_text_additives")),
        ("E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)", ("nutrition", "ingredients", "raw_text_additives")),
        ("E9: Strict Packaging (+OFF additives_tags)", ("nutrition", "ingredients", "additives")),
        ("E10: Nutrition + Categories (No Text)", ("nutrition", "categories")),
        ("E11: Packaging + Categories + Countries", ("nutrition", "ingredients", "additives", "categories", "countries")),
        ("E12: All Features (Extended Metadata)", ("nutrition", "ingredients", "additives", "categories", "countries", "metadata")),
        # Leave-one-out from Raw-Text Packaging (E8)
        ("Raw Ablation: Minus Ingredients", ("nutrition", "raw_text_additives")),
        ("Raw Ablation: Minus Raw Additive Rules", ("nutrition", "ingredients")),
        ("Raw Ablation: Minus Nutrition", ("ingredients", "raw_text_additives")),
    ]

    ablation_rows = []
    for name, groups_tuple in exp_specs:
        res = _eval_modality_fixed(name, groups_tuple, train_raw, y_train, test_raw, y_test, lgbm_params, seed=seed)
        ablation_rows.append(res)
        print(f"[Fixed | {name}] MacroF1={res['macro_f1']:.4f} | NOVA4-F1={res['nova4_f1']:.4f}", flush=True)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_dir / "ablation_results.csv", index=False)

    # 2. Validation-Tuned Modality Comparison (eliminates fixed-capacity bias on small modalities)
    val_tuned_specs = [
        ("E1: Nutrition Only (Raw)", ("nutrition",)),
        ("E3: Ingredients Only (Raw Text)", ("ingredients",)),
        ("E4: Raw-Text Additive Rules Only", ("raw_text_additives",)),
        ("E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)", ("nutrition", "ingredients", "raw_text_additives")),
        ("E9: Strict Packaging (+OFF additives_tags)", ("nutrition", "ingredients", "additives")),
        ("E12: Extended Metadata", ("nutrition", "ingredients", "additives", "categories", "countries", "metadata")),
    ]
    val_tuned_rows = []
    for name, groups_tuple in val_tuned_specs:
        res = _eval_modality_val_tuned(name, groups_tuple, train_raw, y_train, val_raw, y_val, test_raw, y_test, seed=seed)
        val_tuned_rows.append(res)
        print(f"[Val-Tuned | {name}] ValMF1={res['val_macro_f1']:.4f} -> TestMF1={res['macro_f1']:.4f}", flush=True)
    pd.DataFrame(val_tuned_rows).to_csv(results_dir / "ablation_val_tuned.csv", index=False)

    # Plot Fixed Modality Recovery & Raw-Text Ablation
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    rec_df = ablation_df[ablation_df["experiment"].str.startswith("E")].sort_values("macro_f1")
    axes[0].barh(rec_df["experiment"], rec_df["macro_f1"], color="#2a9d8f", edgecolor="black", linewidth=0.5)
    for i, val in enumerate(rec_df["macro_f1"]):
        axes[0].text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("Test Macro F1")
    axes[0].set_title("Modality Recovery (Fixed LightGBM Config)", fontsize=12, fontweight="bold")

    raw_full_f1 = float(ablation_df.loc[ablation_df["experiment"] == "E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)", "macro_f1"].iloc[0])
    abl_raw = ablation_df[ablation_df["experiment"].str.startswith("Raw Ablation:")].copy()
    abl_raw["delta_macro_f1"] = abl_raw["macro_f1"] - raw_full_f1
    abl_raw = abl_raw.sort_values("delta_macro_f1")
    min_d = float(abl_raw["delta_macro_f1"].min())
    axes[1].barh(abl_raw["experiment"], abl_raw["delta_macro_f1"], color="#e76f51", edgecolor="black", linewidth=0.5)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_xlim(min_d * 1.32, 0.02)
    for i, val in enumerate(abl_raw["delta_macro_f1"]):
        axes[1].text(val - 0.005, i, f"{val:+.4f}", va="center", ha="right", fontsize=8.5, fontweight="bold")
    axes[1].set_xlabel("Change in Macro F1 vs Raw-Text Packaging Model")
    axes[1].set_title(f"Raw-Text Packaging Ablation (Full Raw F1 = {raw_full_f1:.4f})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "11_information_recovery_and_ablation.png", dpi=200)
    plt.close(fig)

    n4_df = ablation_df[ablation_df["experiment"].str.startswith("E")].sort_values("nova4_f1")
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y_pos = np.arange(len(n4_df))
    ax.barh(y_pos - 0.18, n4_df["nova4_precision"], height=0.35, label="NOVA 4 Precision", color="#457b9d")
    ax.barh(y_pos + 0.18, n4_df["nova4_recall"], height=0.35, label="NOVA 4 Recall", color="#e76f51")
    ax.plot(n4_df["nova4_f1"], y_pos, "o-", color="#1d3557", label="NOVA 4 F1", linewidth=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(n4_df["experiment"])
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("Score")
    ax.set_title("NOVA 4 Detection Recovery Across Provenance Modalities", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "15_nova4_recovery_by_modality.png", dpi=200)
    plt.close(fig)

    # 3. Feature Importance, SHAP & Error Analysis on Validation-Selected raw_text_packaging Model
    best_model = joblib.load(results_dir / "best_model" / "best_benchmark_model.joblib")
    raw_ext = joblib.load(results_dir / "best_model" / "raw_text_feature_extractor.joblib")
    ext_model = joblib.load(results_dir / "best_model" / "best_extended_model.joblib")
    extended_ext = joblib.load(results_dir / "best_model" / "extended_feature_extractor.joblib")

    with open(results_dir / "best_model" / "best_model_metadata.json", "r", encoding="utf-8") as f:
        best_meta = json.load(f)
    best_name = best_meta["best_benchmark_model"]

    X_train_raw_df = raw_ext.transform(train_raw)
    X_test_raw_df = raw_ext.transform(test_raw)
    if not isinstance(X_train_raw_df, pd.DataFrame):
        raw_cols = list(raw_ext.get_feature_names_out())
        X_train_raw_df = pd.DataFrame(X_train_raw_df, columns=raw_cols)
        X_test_raw_df = pd.DataFrame(X_test_raw_df, columns=raw_cols)
    else:
        raw_cols = list(X_test_raw_df.columns)

    X_train_np = X_train_raw_df.to_numpy(dtype=np.float32)
    X_test_np = X_test_raw_df.to_numpy(dtype=np.float32)

    tree_model = best_model
    if hasattr(best_model, "models_dict"):
        tree_model = best_model.models_dict.get("XGBoost", best_model.models_dict.get("LightGBM", list(best_model.models_dict.values())[0]))

    if hasattr(tree_model, "feature_importances_"):
        importances = np.asarray(tree_model.feature_importances_, dtype=float)
        imp_df = pd.DataFrame({"feature": raw_cols, "importance": importances}).sort_values("importance", ascending=False)
        imp_df.to_csv(results_dir / "best_model_feature_importance.csv", index=False)

        top25 = imp_df.head(25).sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 7.5))
        ax.barh(top25["feature"], top25["importance"], color="#264653", edgecolor="black", linewidth=0.4)
        ax.set_title(f"Top 25 Raw-Text Packaging Features — {best_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Model Feature Importance")
        plt.tight_layout()
        plt.savefig(plots_dir / "12_top_feature_importance.png", dpi=200)
        plt.close(fig)

    rng = np.random.default_rng(seed)
    shap_indices = []
    for cls in NOVA_CLASSES:
        cls_idx = np.where(y_test == cls)[0]
        shap_indices.extend(rng.choice(cls_idx, size=min(375, len(cls_idx)), replace=False).tolist())
    shap_indices = np.array(shap_indices)
    X_shap = X_test_raw_df.iloc[shap_indices]

    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_shap.to_numpy(dtype=np.float32))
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

    shap_imp_df = pd.DataFrame(mean_abs_per_class, index=raw_cols, columns=["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"])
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
    ax.set_title(f"SHAP Mean |Impact| by NOVA Class (Raw-Text Packaging — {best_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value| (margin impact)")
    plt.tight_layout()
    plt.savefig(plots_dir / "13_shap_summary_by_class.png", dpi=200)
    plt.close(fig)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_n4, X_shap, max_display=18, show=False)
    plt.title(f"SHAP Directional Impact on NOVA 4 (Raw-Text Packaging — {best_name})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "13b_shap_nova4_beeswarm.png", dpi=200)
    plt.close()

    # Error analysis
    is_xgb = "xgb" in best_name.lower()
    raw_pred = np.asarray(best_model.predict(X_test_np)).ravel().astype(int)
    y_pred_raw = raw_pred + 1 if is_xgb else raw_pred
    y_proba_raw = np.asarray(best_model.predict_proba(X_test_np), dtype=float)
    pred_conf = y_proba_raw.max(axis=1)

    err_mask = y_pred_raw != y_test
    err_df = test_raw.loc[err_mask, ["code", "product_name_clean", "ingredients_text_clean", "has_ingredients_text", "energy_kcal_100g", "sugars_100g"]].copy()
    err_df["true_nova"] = y_test[err_mask]
    err_df["pred_nova"] = y_pred_raw[err_mask]
    err_df["pred_confidence"] = pred_conf[err_mask]
    err_df.sort_values("pred_confidence", ascending=False).head(100).to_csv(results_dir / "sample_misclassified_products.csv", index=False)

    confusion_pairs = (
        pd.DataFrame({"true": y_test[err_mask], "pred": y_pred_raw[err_mask]})
        .value_counts()
        .reset_index(name="count")
    )
    error_summary = {
        "best_model": f"{best_name} (raw_text_packaging)",
        "total_test_samples": int(len(y_test)),
        "total_errors": int(err_mask.sum()),
        "error_rate_pct": round(float(100.0 * err_mask.mean()), 2),
        "mean_confidence_correct": round(float(pred_conf[~err_mask].mean()), 4),
        "mean_confidence_errors": round(float(pred_conf[err_mask].mean()), 4),
        "missing_ingredients_pct_correct": round(float(100.0 * (test_raw.loc[~err_mask, "has_ingredients_text"] == 0).mean()), 2),
        "missing_ingredients_pct_errors": round(float(100.0 * (test_raw.loc[err_mask, "has_ingredients_text"] == 0).mean()), 2),
        "top_confusion_pairs": confusion_pairs.head(8).to_dict(orient="records"),
    }
    with open(results_dir / "error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(error_summary, f, indent=2)

    # 4. Subgroup Robustness
    X_test_ext_np = extended_ext.transform(test_raw)
    if isinstance(X_test_ext_np, pd.DataFrame):
        X_test_ext_np = X_test_ext_np.to_numpy(dtype=np.float32)
    y_pred_ext = np.asarray(ext_model.predict(X_test_ext_np)).ravel().astype(int)
    train_brands = set(train_raw["brands_clean"].dropna().astype(str)) - {""}
    robust_df = _subgroup_robustness(test_raw, y_test, y_pred_raw, y_pred_ext, train_brands)
    robust_df.to_csv(results_dir / "robustness_subgroups.csv", index=False)

    # 5. 2D Visualizations:
    #    - Out-of-sample PCA (fit on train, transform test)
    #    - Out-of-sample Linear Discriminant Analysis (LDA, fit on train, transform test)
    #    - Exploratory test-subset t-SNE (explicitly labelled as non-parametric test-subset embedding)
    scaler_vis = StandardScaler().fit(X_train_np)
    X_train_scaled = scaler_vis.transform(X_train_np)
    pca_2d = PCA(n_components=2, random_state=seed).fit(X_train_scaled)
    pca_50 = PCA(n_components=50, random_state=seed).fit(X_train_scaled)
    lda_2d = LinearDiscriminantAnalysis(n_components=2).fit(X_train_scaled, y_train)

    vis_idx = []
    for cls in NOVA_CLASSES:
        cls_idx = np.where(y_test == cls)[0]
        vis_idx.extend(rng.choice(cls_idx, size=min(1000, len(cls_idx)), replace=False).tolist())
    vis_idx = np.array(vis_idx)

    X_test_vis_scaled = scaler_vis.transform(X_test_np[vis_idx])
    Z_pca = pca_2d.transform(X_test_vis_scaled)
    Z_lda = lda_2d.transform(X_test_vis_scaled)
    Z_tsne = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=seed).fit_transform(
        pca_50.transform(X_test_vis_scaled)
    )
    y_vis = y_test[vis_idx]

    palette = {1: "#2a9d8f", 2: "#e9c46a", 3: "#f4a261", 4: "#e76f51"}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for cls in NOVA_CLASSES:
        m = y_vis == cls
        axes[0].scatter(Z_pca[m, 0], Z_pca[m, 1], s=10, alpha=0.5, color=palette[cls], label=f"NOVA {cls}")
        axes[1].scatter(Z_lda[m, 0], Z_lda[m, 1], s=10, alpha=0.5, color=palette[cls], label=f"NOVA {cls}")
        axes[2].scatter(Z_tsne[m, 0], Z_tsne[m, 1], s=10, alpha=0.5, color=palette[cls], label=f"NOVA {cls}")

    axes[0].set_title(
        f"Out-of-Sample 2D PCA\n(Fit on Train, Var: {pca_2d.explained_variance_ratio_.sum()*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(markerscale=2)

    axes[1].set_title(
        "Out-of-Sample 2D LDA\n(Supervised Transform Fit on Train Only)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("LD 1")
    axes[1].set_ylabel("LD 2")
    axes[1].legend(markerscale=2)

    axes[2].set_title(
        "Exploratory Test-Subset t-SNE\n(Non-Parametric Embedding of 4k Test Subset)",
        fontsize=11,
        fontweight="bold",
    )
    axes[2].set_xlabel("t-SNE 1")
    axes[2].set_ylabel("t-SNE 2")
    axes[2].legend(markerscale=2)

    plt.tight_layout()
    plt.savefig(plots_dir / "14_2d_class_separation_pca_tsne.png", dpi=200)
    plt.close(fig)

    return {
        "ablation_experiments": len(ablation_df) + len(val_tuned_rows),
        "fixed_ablation_experiments": len(ablation_df),
        "val_tuned_modality_experiments": len(val_tuned_rows),
        "robustness_subgroups": len(robust_df),
        "error_summary": error_summary,
        "pca_2d_explained_var_pct": round(float(pca_2d.explained_variance_ratio_.sum() * 100), 2),
    }
