"""Phase 1 Comprehensive Preprocessing, Missingness, Nutrition, Text & Split Audit."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
RAW_PARQUET = Path("data/raw/food.parquet")


def main() -> None:
    print("Loading datasets for Phase 1 audit...", flush=True)
    raw_stat = RAW_PARQUET.stat() if RAW_PARQUET.exists() else None

    # Skipping redundant full df_valid load (stats already in st1/eda)
    tr_full = pd.read_parquet(PROCESSED_DIR / "train_full.parquet")
    va_full = pd.read_parquet(PROCESSED_DIR / "val_full.parquet")
    te_full = pd.read_parquet(PROCESSED_DIR / "test_full.parquet")

    tr_b = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")
    va_b = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet")
    te_b = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet")

    with open(PROCESSED_DIR / "stage1_summary.json", "r", encoding="utf-8") as f:
        st1 = json.load(f)
    with open(PROCESSED_DIR / "stage3_preprocessing_summary.json", "r", encoding="utf-8") as f:
        st3 = json.load(f)
    with open(PROCESSED_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)

    # 1. Check HTML residue & non-Latin / skeleton issues on cleaned splits
    all_clean = pd.concat([tr_full, va_full, te_full], ignore_index=True)
    has_ing = all_clean["ingredients_text_clean"].fillna("") != ""
    empty_skel_with_ing = has_ing & (all_clean["ingr_skeleton"].fillna("") == "")
    short_skel_with_ing = has_ing & (all_clean["ingr_skeleton"].fillna("").str.len() < 20)
    # Check non-Latin characters cleanly (actual Unicode range in RE2/Python)
    non_latin_re = "[^\x00-\x7f\u00c0-\u024f]"
    non_latin_ing = has_ing & all_clean["ingredients_text_clean"].str.contains(non_latin_re, regex=True)

    # Check salt vs sodium consistency
    both_ss = all_clean["salt_100g"].notna() & all_clean["sodium_100g"].notna()
    ss_diff = (all_clean.loc[both_ss, "salt_100g"] - all_clean.loc[both_ss, "sodium_100g"] * 2.5).abs()
    ss_inconsistent = int((ss_diff > 1.0).sum())

    # Macro sum > 105g
    macro_cols = ["fat_100g", "carbohydrates_100g", "proteins_100g"]
    macro_sum = all_clean[macro_cols].fillna(0.0).sum(axis=1)
    macro_gt_105 = int((macro_sum > 105.0).sum())

    # Zero nutrition check
    zero_kcal = int((all_clean["energy_kcal_100g"] == 0).sum())
    all_zero_macros = int(((all_clean["energy_kcal_100g"] == 0) & (all_clean["fat_100g"] == 0) & (all_clean["carbohydrates_100g"] == 0) & (all_clean["proteins_100g"] == 0)).sum())

    # Check raw E-numbers stripped by skeleton
    has_enum = all_clean["ingredients_text_clean"].str.contains(r"\be\s?[1-9]\d{2,3}[a-z]?\b", regex=True)

    # Check train/val/test bench exact ingredients overlap (skeleton < 20 chars or non-latin)
    tr_ing_set = set(tr_b.loc[tr_b["ingredients_text_clean"] != "", "ingredients_text_clean"])
    te_ing_set = set(te_b.loc[te_b["ingredients_text_clean"] != "", "ingredients_text_clean"])
    shared_exact_ing_bench = tr_ing_set & te_ing_set
    te_rows_shared_exact_ing_bench = int(te_b["ingredients_text_clean"].isin(shared_exact_ing_bench).sum())

    # Check full overlap of exact ingredients text
    tr_full_ing = set(tr_full.loc[tr_full["ingredients_text_clean"] != "", "ingredients_text_clean"])
    te_full_ing = set(te_full.loc[te_full["ingredients_text_clean"] != "", "ingredients_text_clean"])
    shared_exact_ing_full = tr_full_ing & te_full_ing
    te_rows_shared_exact_ing_full = int(te_full["ingredients_text_clean"].isin(shared_exact_ing_full).sum())

    # Check examples of shared_exact_ing_bench
    shared_samples = (
        te_b.loc[te_b["ingredients_text_clean"].isin(shared_exact_ing_bench), "ingredients_text_clean"]
        .value_counts()
        .head(15)
        .to_dict()
    )

    stats = {
        "dataset_source": "Open Food Facts Product Database (Hugging Face: openfoodfacts/product-database)",
        "dataset_license": "Open Database License (ODbL)",
        "raw_file_size_bytes": int(raw_stat.st_size) if raw_stat else st1.get("file_size_bytes"),
        "raw_file_mtime_utc": datetime.fromtimestamp(raw_stat.st_mtime, tz=timezone.utc).isoformat() if raw_stat else "2026-11-28",
        "raw_total_rows": st1["total_rows"],
        "raw_valid_nova_rows": st1["valid_nova_rows"],
        "raw_num_columns": st1["num_columns"],
        "clean_total_rows": int(len(all_clean)),
        "contradictory_clones_removed": st3["contradictory_clone_rows_removed"],
        "consistent_clones_removed": st3["consistent_clones_removed"],
        "splits_full": {
            "train": int(len(tr_full)),
            "val": int(len(va_full)),
            "test": int(len(te_full)),
        },
        "splits_bench": {
            "train": int(len(tr_b)),
            "val": int(len(va_b)),
            "test": int(len(te_b)),
        },
        "nova_distribution_clean_full": all_clean["nova_group"].value_counts().sort_index().to_dict(),
        "nova_distribution_bench_train": tr_b["nova_group"].value_counts().sort_index().to_dict(),
        "nova_distribution_bench_val": va_b["nova_group"].value_counts().sort_index().to_dict(),
        "nova_distribution_bench_test": te_b["nova_group"].value_counts().sort_index().to_dict(),
        "top_10_languages_clean": all_clean["lang"].fillna("unknown").value_counts().head(10).to_dict(),
        "text_and_skeleton_audit": {
            "rows_with_ingredients_text": int(has_ing.sum()),
            "rows_with_non_latin_ingredients": int(non_latin_ing.sum()),
            "rows_with_ingredients_but_empty_skeleton": int(empty_skel_with_ing.sum()),
            "rows_with_ingredients_but_skeleton_lt20": int(short_skel_with_ing.sum()),
            "rows_containing_raw_e_numbers": int(has_enum.sum()),
            "bench_test_rows_sharing_exact_ingredients_with_train": te_rows_shared_exact_ing_bench,
            "full_test_rows_sharing_exact_ingredients_with_train": te_rows_shared_exact_ing_full,
            "top_shared_exact_ingredients_bench_sample": shared_samples,
        },
        "nutrition_audit": {
            "salt_sodium_inconsistent_gt_1g": ss_inconsistent,
            "macro_sum_gt_105g": macro_gt_105,
            "zero_energy_kcal_rows": zero_kcal,
            "all_zero_macros_rows": all_zero_macros,
            "outliers_sanitized_in_stage3": st3["outliers_set_to_nan"],
        },
        "missingness_summary_pct": eda["missing_pct"],
        "missingness_by_nova_pct": eda["missing_by_nova_pct"],
        "cross_split_overlap_full": st3["full_overlap_train_vs_test"],
        "cross_split_overlap_bench": st3["bench_overlap_train_vs_test"],
    }

    with open("DATASET_STATISTICS.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(json.dumps(stats["text_and_skeleton_audit"], indent=2, ensure_ascii=False))
    print(json.dumps(stats["nutrition_audit"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
