"""Stage 3: Data cleaning, outlier sanitization, missingness structuring, and leakage-safe splitting."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

EXTRACTED_PARQUET = Path("data/processed/nova_valid_products.parquet")
PROCESSED_DIR = Path("data/processed")

NUTRITION_100G_COLS = [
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


def normalize_text(series: pd.Series) -> pd.Series:
    """Lowercase, normalize delimiters/whitespace, and replace nulls with empty strings."""
    s = series.fillna("").astype(str).str.lower()
    s = s.str.replace(r"[\r\n\t;•|]+", ", ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def _has_non_empty_list(val: Any) -> int:
    if isinstance(val, (list, np.ndarray)):
        return int(len(val) > 0)
    return 0


def _stable_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()


def clean_and_split(
    parquet_path: Path = EXTRACTED_PARQUET,
    out_dir: Path = PROCESSED_DIR,
    bench_train_size: int = 80_000,
    bench_test_size: int = 20_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Clean extracted dataset and create leakage-safe stratified group train/test splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path)
    raw_count = len(df)

    # 1. Deduplicate exact barcodes (keep entry with highest completeness proxy / lowest missingness)
    df["_non_null_score"] = df.notna().sum(axis=1)
    df = df.sort_values(["code", "_non_null_score"], ascending=[True, False])
    df = df.drop_duplicates(subset=["code"], keep="first").drop(columns=["_non_null_score"])
    after_code_dedup = len(df)

    # 2. Normalize key text columns
    df["product_name_clean"] = normalize_text(df["product_name"])
    df["generic_name_clean"] = normalize_text(df["generic_name"])
    df["ingredients_text_clean"] = normalize_text(df["ingredients_text"])
    df["brands_clean"] = normalize_text(df["brands"])

    # 3. Drop exact duplicate (product_name_clean, ingredients_text_clean, nova_group) when both are non-empty
    both_non_empty = (df["product_name_clean"] != "") & (df["ingredients_text_clean"] != "")
    dup_mask = both_non_empty & df.duplicated(
        subset=["product_name_clean", "ingredients_text_clean", "nova_group"],
        keep="first",
    )
    df = df.loc[~dup_mask].reset_index(drop=True)
    after_exact_clone_dedup = len(df)

    # 4. Sanitize physically impossible nutrition outliers (set to NaN rather than clipping blindly)
    outlier_replaced: dict[str, int] = {}
    for col in [c for c in NUTRITION_100G_COLS if c != "energy_kcal_100g"]:
        invalid = (df[col] < 0) | (df[col] > 100)
        outlier_replaced[col] = int(invalid.sum())
        df.loc[invalid, col] = np.nan

    invalid_kcal = (df["energy_kcal_100g"] < 0) | (df["energy_kcal_100g"] > 950)
    outlier_replaced["energy_kcal_100g"] = int(invalid_kcal.sum())
    df.loc[invalid_kcal, "energy_kcal_100g"] = np.nan

    # Consistency check: if salt is missing but sodium is present, derive salt = sodium * 2.5 (and vice versa)
    salt_from_na = df["salt_100g"].isna() & df["sodium_100g"].notna()
    df.loc[salt_from_na, "salt_100g"] = (df.loc[salt_from_na, "sodium_100g"] * 2.5).clip(upper=100)
    na_from_salt = df["sodium_100g"].isna() & df["salt_100g"].notna()
    df.loc[na_from_salt, "sodium_100g"] = (df.loc[na_from_salt, "salt_100g"] / 2.5).clip(upper=100)

    # 5. Missingness indicators & confirmed absence vs unknown distinction
    df["has_ingredients_text"] = (df["ingredients_text_clean"] != "").astype(np.int8)
    df["has_product_name"] = (df["product_name_clean"] != "").astype(np.int8)
    df["has_categories"] = df["categories_tags"].apply(_has_non_empty_list).astype(np.int8)
    df["has_countries"] = df["countries_tags"].apply(_has_non_empty_list).astype(np.int8)
    df["has_brands"] = (df["brands_clean"] != "").astype(np.int8)
    df["has_nutrition"] = df[
        ["energy_kcal_100g", "fat_100g", "carbohydrates_100g", "proteins_100g", "salt_100g"]
    ].notna().any(axis=1).astype(np.int8)

    # Distinguish missing additive info (no ingredients text) vs confirmed 0 additives
    df["additives_tag_count"] = df["additives_tags"].apply(
        lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0
    ).astype(np.int32)
    df["additives_known_zero"] = (
        (df["has_ingredients_text"] == 1) & (df["additives_tag_count"] == 0)
    ).astype(np.int8)
    df["additives_unknown"] = (
        (df["has_ingredients_text"] == 0) & (df["additives_tag_count"] == 0)
    ).astype(np.int8)

    # Ensure list columns are plain Python lists for reliable Parquet serialization
    list_cols = [
        "ingredients_tags",
        "additives_tags",
        "categories_tags",
        "countries_tags",
        "main_countries_tags",
        "brands_tags",
        "labels_tags",
        "allergens_tags",
        "traces_tags",
        "packaging_tags",
    ]
    for col in list_cols:
        df[col] = df[col].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])

    # 6. Leakage-safe group key:
    # Products with identical non-trivial ingredient lists (>= 12 chars) share the same group
    # so different pack sizes/barcodes of the same recipe cannot straddle train and test.
    ingr_long = df["ingredients_text_clean"].str.len() >= 12
    group_keys = np.where(
        ingr_long,
        "ingr_" + df["ingredients_text_clean"].map(_stable_hash),
        np.where(
            df["product_name_clean"] != "",
            "name_" + df["product_name_clean"].map(_stable_hash),
            "code_" + df["code"].astype(str),
        ),
    )
    df["split_group_id"] = group_keys

    # 7. StratifiedGroupKFold (5 folds -> 80% train / 20% test)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    y = df["nova_group"].to_numpy()
    groups = df["split_group_id"].to_numpy()
    train_idx, test_idx = next(sgkf.split(df, y, groups))

    train_full = df.iloc[train_idx].reset_index(drop=True)
    test_full = df.iloc[test_idx].reset_index(drop=True)

    # Verify zero overlap across barcodes, group keys, and non-empty ingredient recipes
    shared_codes = len(set(train_full["code"]).intersection(set(test_full["code"])))
    shared_groups = len(set(train_full["split_group_id"]).intersection(set(test_full["split_group_id"])))

    train_full.to_parquet(out_dir / "train_full.parquet", index=False)
    test_full.to_parquet(out_dir / "test_full.parquet", index=False)

    # 8. Build controlled stratified benchmark subsets (80k train / 20k test)
    # Drawn strictly within train_full and test_full so zero group leakage is guaranteed.
    def _stratified_sample(frame: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
        if len(frame) <= target_n:
            return frame.copy()
        rng = np.random.default_rng(seed)
        parts = []
        counts = frame["nova_group"].value_counts()
        props = counts / len(frame)
        alloc = (props * target_n).round().astype(int)
        # Adjust rounding diff on majority class
        diff = target_n - int(alloc.sum())
        alloc.iloc[0] += diff
        for cls, n_take in alloc.items():
            sub = frame[frame["nova_group"] == cls]
            chosen = rng.choice(sub.index.to_numpy(), size=min(int(n_take), len(sub)), replace=False)
            parts.append(frame.loc[chosen])
        return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_bench = _stratified_sample(train_full, bench_train_size, random_state)
    test_bench = _stratified_sample(test_full, bench_test_size, random_state + 1)

    train_bench.to_parquet(out_dir / "train_bench.parquet", index=False)
    test_bench.to_parquet(out_dir / "test_bench.parquet", index=False)

    summary = {
        "raw_valid_rows": int(raw_count),
        "after_barcode_dedup": int(after_code_dedup),
        "after_exact_clone_dedup": int(after_exact_clone_dedup),
        "clones_removed": int(after_code_dedup - after_exact_clone_dedup),
        "outliers_set_to_nan": outlier_replaced,
        "train_full_rows": int(len(train_full)),
        "test_full_rows": int(len(test_full)),
        "train_full_nova_pct": (train_full["nova_group"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict(),
        "test_full_nova_pct": (test_full["nova_group"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict(),
        "shared_codes_train_test": int(shared_codes),
        "shared_groups_train_test": int(shared_groups),
        "train_bench_rows": int(len(train_bench)),
        "test_bench_rows": int(len(test_bench)),
        "train_bench_nova_counts": train_bench["nova_group"].value_counts().sort_index().to_dict(),
        "test_bench_nova_counts": test_bench["nova_group"].value_counts().sort_index().to_dict(),
    }

    with open(out_dir / "stage3_preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary
