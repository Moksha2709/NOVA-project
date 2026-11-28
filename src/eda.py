"""Stage 2: Exploratory Data Analysis (EDA) on extracted valid NOVA products."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.visualization import plot_missing_values, plot_nova_distribution

sns.set_theme(style="whitegrid", context="notebook")

EXTRACTED_PARQUET = Path("data/processed/nova_valid_products.parquet")
PLOTS_DIR = Path("results/plots")
EDA_REPORT_PATH = Path("data/processed/eda_summary.json")


def run_eda(
    parquet_path: Path = EXTRACTED_PARQUET,
    plots_dir: Path = PLOTS_DIR,
    report_path: Path = EDA_REPORT_PATH,
) -> dict[str, Any]:
    """Perform comprehensive Stage 2 EDA and save summary stats + plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet_path)
    n_rows = len(df)

    # 1. Class distribution
    nova_counts = df["nova_group"].value_counts().sort_index()
    plot_nova_distribution(nova_counts, plots_dir / "01_nova_class_distribution.png")

    # 2. Duplicate & language analysis
    dup_code_count = int(df["code"].duplicated(keep="first").sum())
    df["norm_name"] = df["product_name"].fillna("").str.strip().str.lower()
    df["norm_ingr"] = df["ingredients_text"].fillna("").str.strip().str.lower()
    non_empty_ingr_mask = df["norm_ingr"] != ""
    dup_ingr_text_count = int(df.loc[non_empty_ingr_mask, "norm_ingr"].duplicated().sum())
    dup_name_ingr_count = int(
        df.loc[non_empty_ingr_mask, ["norm_name", "norm_ingr"]].duplicated().sum()
    )
    top_langs = df["lang"].fillna("unknown").value_counts().head(15).to_dict()

    # 3. Missingness analysis (treating empty list/string as missing)
    list_cols = [
        "ingredients_tags",
        "additives_tags",
        "categories_tags",
        "countries_tags",
        "brands_tags",
        "labels_tags",
        "allergens_tags",
        "traces_tags",
        "packaging_tags",
    ]
    text_cols = ["product_name", "generic_name", "ingredients_text", "brands", "quantity", "serving_size"]
    nutr_cols = [
        "energy_kcal_100g",
        "fat_100g",
        "saturated_fat_100g",
        "carbohydrates_100g",
        "sugars_100g",
        "fiber_100g",
        "proteins_100g",
        "salt_100g",
        "sodium_100g",
    ]

    missing_pct: dict[str, float] = {}
    for col in text_cols:
        is_miss = df[col].isna() | (df[col].astype(str).str.strip() == "")
        missing_pct[col] = float(100.0 * is_miss.mean())
    for col in list_cols:
        is_miss = df[col].isna() | (df[col].apply(lambda x: len(x) == 0 if isinstance(x, (list, np.ndarray)) else True))
        missing_pct[col] = float(100.0 * is_miss.mean())
    for col in nutr_cols + ["ingredients_n", "additives_n"]:
        missing_pct[col] = float(100.0 * df[col].isna().mean())

    missing_series = pd.Series(missing_pct)
    plot_missing_values(missing_series, plots_dir / "02_missing_values.png")

    # Missingness by NOVA class for key modalities
    key_miss_df = pd.DataFrame({"nova_group": df["nova_group"]})
    key_miss_df["missing_ingredients_text"] = (
        df["ingredients_text"].isna() | (df["ingredients_text"].astype(str).str.strip() == "")
    ).astype(float) * 100
    key_miss_df["missing_additives_n"] = df["additives_n"].isna().astype(float) * 100
    key_miss_df["missing_categories"] = (
        df["categories_tags"].apply(lambda x: len(x) == 0 if isinstance(x, (list, np.ndarray)) else True)
    ).astype(float) * 100
    key_miss_df["missing_energy_kcal"] = df["energy_kcal_100g"].isna().astype(float) * 100
    key_miss_df["missing_sugars"] = df["sugars_100g"].isna().astype(float) * 100
    miss_by_nova = key_miss_df.groupby("nova_group").mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    miss_by_nova.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.5)
    ax.set_title("Missing Value Rate (%) by NOVA Group", fontsize=13, fontweight="bold")
    ax.set_ylabel("Missing Rate (%)")
    ax.set_xlabel("NOVA Group")
    ax.set_xticklabels([f"NOVA {i}" for i in miss_by_nova.index], rotation=0)
    ax.legend(title="Feature Modality", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(plots_dir / "03_missing_by_nova.png", dpi=200)
    plt.close(fig)

    # 4. Feature analysis: ingredient text length, ingredients_n, additives_n, nutrition medians & outliers
    df["ingredient_text_len"] = df["ingredients_text"].fillna("").astype(str).str.len()
    df["n_categories"] = df["categories_tags"].apply(lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0)

    outlier_stats = {}
    for col in ["fat_100g", "saturated_fat_100g", "carbohydrates_100g", "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g"]:
        s = df[col].dropna()
        outlier_stats[col] = {
            "lt_0": int((s < 0).sum()),
            "gt_100": int((s > 100).sum()),
            "p99": float(s.quantile(0.99)) if len(s) else np.nan,
        }
    ek = df["energy_kcal_100g"].dropna()
    outlier_stats["energy_kcal_100g"] = {
        "lt_0": int((ek < 0).sum()),
        "gt_950": int((ek > 950).sum()),
        "p99": float(ek.quantile(0.99)) if len(ek) else np.nan,
    }

    # Clipped copy for clean visualization of nutrition distributions across NOVA 1-4
    nutr_plot_cols = ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "sugars_100g", "salt_100g", "proteins_100g", "fiber_100g"]
    nutr_medians = df.groupby("nova_group")[nutr_plot_cols].median().round(3)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    plot_specs = [
        ("energy_kcal_100g", "Energy (kcal / 100g)", (0, 900)),
        ("sugars_100g", "Sugars (g / 100g)", (0, 100)),
        ("fat_100g", "Fat (g / 100g)", (0, 100)),
        ("salt_100g", "Salt (g / 100g)", (0, 10)),
        ("proteins_100g", "Proteins (g / 100g)", (0, 60)),
        ("fiber_100g", "Fiber (g / 100g)", (0, 30)),
    ]
    sample_df = df.sample(n=min(100_000, n_rows), random_state=42)
    for ax, (col, title, xlim) in zip(axes.flat, plot_specs):
        sub = sample_df[["nova_group", col]].dropna()
        sub = sub[(sub[col] >= xlim[0]) & (sub[col] <= xlim[1])]
        sns.boxplot(data=sub, x="nova_group", y=col, ax=ax, hue="nova_group", palette="Set2", legend=False, showfliers=False)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("NOVA Group")
        ax.set_ylabel("")
    fig.suptitle("Nutritional Profiles Across NOVA Groups (100k Stratified/Random Sample, Outliers Hidden)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "04_nutrition_by_nova.png", dpi=200)
    plt.close(fig)

    # Ingredients & additives counts across NOVA 1-4
    ing_add_summary = df.groupby("nova_group")[["ingredients_n", "additives_n", "ingredient_text_len", "ingredients_from_palm_oil_n"]].agg(["median", "mean"]).round(3)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (col, title, cap) in zip(
        axes,
        [
            ("ingredients_n", "Number of Ingredients", 50),
            ("additives_n", "Number of Additives", 15),
            ("ingredient_text_len", "Ingredient Text Length (chars)", 800),
        ],
    ):
        sub = sample_df[["nova_group", col]].dropna()
        sub = sub[(sub[col] >= 0) & (sub[col] <= cap)]
        sns.boxplot(data=sub, x="nova_group", y=col, ax=ax, hue="nova_group", palette="Set2", legend=False, showfliers=False)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("NOVA Group")
    fig.suptitle("Ingredient & Additive Complexity by NOVA Group", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "05_ingredients_additives_by_nova.png", dpi=200)
    plt.close(fig)

    # 5. Correlation heatmap of numerical features
    corr_cols = [
        "nova_group",
        "ingredients_n",
        "additives_n",
        "ingredient_text_len",
        "ingredients_from_palm_oil_n",
        "with_sweeteners",
        "energy_kcal_100g",
        "fat_100g",
        "saturated_fat_100g",
        "carbohydrates_100g",
        "sugars_100g",
        "fiber_100g",
        "proteins_100g",
        "salt_100g",
    ]
    corr_df = df[corr_cols].copy()
    for c in ["fat_100g", "saturated_fat_100g", "carbohydrates_100g", "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g"]:
        corr_df[c] = corr_df[c].clip(lower=0, upper=100)
    corr_df["energy_kcal_100g"] = corr_df["energy_kcal_100g"].clip(lower=0, upper=950)
    corr_mat = corr_df.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7.5})
    ax.set_title("Spearman Correlation Heatmap (Packaging Numerical Features & NOVA Group)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "06_numeric_correlation_heatmap.png", dpi=200)
    plt.close(fig)

    # 6. Top categories & additives by NOVA
    top_cat_by_nova = {}
    for g in [1, 2, 3, 4]:
        sub_cats = df.loc[df["nova_group"] == g, "categories_tags"].dropna().explode()
        top_cat_by_nova[str(g)] = sub_cats.value_counts().head(8).to_dict()

    top_additives = df["additives_tags"].dropna().explode().value_counts().head(15)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    top_additives.sort_values().plot(kind="barh", ax=ax, color="#e76f51", edgecolor="black", linewidth=0.4)
    ax.set_title("Top 15 Most Frequent Additives in NOVA-Labelled Products", fontsize=12, fontweight="bold")
    ax.set_xlabel("Product Count")
    plt.tight_layout()
    plt.savefig(plots_dir / "07_top_additives.png", dpi=200)
    plt.close(fig)

    # 7. Label reliability / anomaly diagnostics
    nova1_with_additives = int(((df["nova_group"] == 1) & (df["additives_n"].fillna(0) > 0)).sum())
    nova4_zero_additives = int(((df["nova_group"] == 4) & (df["additives_n"].fillna(0) == 0)).sum())
    nova4_no_ingredients = int(
        ((df["nova_group"] == 4) & (df["ingredients_text"].fillna("").str.strip() == "")).sum()
    )

    summary = {
        "n_rows": int(n_rows),
        "nova_counts": {str(k): int(v) for k, v in nova_counts.items()},
        "nova_pct": {str(k): round(100.0 * int(v) / n_rows, 2) for k, v in nova_counts.items()},
        "duplicate_barcodes": dup_code_count,
        "duplicate_nonempty_ingredients_text": dup_ingr_text_count,
        "duplicate_name_plus_ingredients": dup_name_ingr_count,
        "top_languages": top_langs,
        "missing_pct": {k: round(v, 2) for k, v in missing_pct.items()},
        "missing_by_nova_pct": miss_by_nova.round(2).to_dict(),
        "outlier_stats": outlier_stats,
        "nutrition_medians_by_nova": nutr_medians.to_dict(),
        "ingredients_additives_summary": {
            f"{col}_{stat}": val.to_dict()
            for (col, stat), val in ing_add_summary.items()
        },
        "top_categories_by_nova": top_cat_by_nova,
        "top_additives": top_additives.to_dict(),
        "label_reliability_diagnostics": {
            "nova1_with_additives_gt_0": nova1_with_additives,
            "nova4_with_additives_eq_0": nova4_zero_additives,
            "nova4_missing_ingredients_text": nova4_no_ingredients,
        },
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary
