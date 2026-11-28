"""Stage 3 (Second-Round Audited): HTML stripping, clone quarantine, near-duplicate overlap audit, and fresh 70/10/20 group split."""

from __future__ import annotations

import hashlib
import html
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

HTML_TAG_RE = re.compile(r"<[^>]+>")
PCT_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%?")
NON_ALPHA_RE = re.compile(r"[^a-zà-ÿ\s]+")
FILLER_WORDS_RE = re.compile(r"\b(?:and|or|of|in|with|de|du|des|et|en|und|mit|con|di|el|la|le|les)\b")


def normalize_text(series: pd.Series) -> pd.Series:
    """Strip HTML markup/entities, lowercase, normalize delimiters/whitespace, and handle nulls."""
    def _clean_one(val: Any) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        txt = html.unescape(str(val))
        txt = HTML_TAG_RE.sub(" ", txt)
        return txt.lower()

    s = series.map(_clean_one)
    s = s.str.replace(r"[\r\n\t;•|]+", ", ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def build_ingredient_skeleton(series: pd.Series) -> pd.Series:
    """Normalize ingredients into a near-duplicate skeleton by removing percentages, digits, punctuation, and fillers."""
    s = series.fillna("").astype(str).str.lower()
    s = s.str.replace(PCT_NUM_RE, " ", regex=True)
    s = s.str.replace(NON_ALPHA_RE, " ", regex=True)
    s = s.str.replace(FILLER_WORDS_RE, " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def _has_non_empty_list(val: Any) -> int:
    if isinstance(val, (list, np.ndarray)):
        return int(len(val) > 0)
    return 0


def _stable_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()


def _sample_by_groups(
    frame: pd.DataFrame,
    target_n: int,
    seed: int,
) -> pd.DataFrame:
    """Stratified group-preserving sample so whole groups stay intact without splitting."""
    if len(frame) <= target_n:
        return frame.copy()

    rng = np.random.default_rng(seed)
    counts = frame["nova_group"].value_counts()
    props = counts / len(frame)
    alloc = (props * target_n).round().astype(int)

    selected_parts = []
    used_groups: set[str] = set()
    for cls, n_take in alloc.items():
        sub = frame[(frame["nova_group"] == cls) & (~frame["split_group_id"].isin(used_groups))]
        grp_counts = sub.groupby("split_group_id", sort=False).size()
        gids = grp_counts.index.to_numpy()
        rng.shuffle(gids)
        chosen_gids = []
        acc = 0
        for gid in gids:
            sz = int(grp_counts[gid])
            if acc + sz <= n_take or acc == 0:
                chosen_gids.append(gid)
                acc += sz
            if acc >= n_take:
                break
        used_groups.update(chosen_gids)
        selected_parts.append(sub[sub["split_group_id"].isin(chosen_gids)])

    sampled = pd.concat(selected_parts, ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def compute_overlap_diagnostics(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict[str, Any]:
    """Check exact and near-duplicate overlap between train_df and eval_df across identifiers and text."""
    out: dict[str, Any] = {}
    n_eval = max(len(eval_df), 1)

    for col in ["code", "split_group_id", "product_name_clean", "ingredients_text_clean"]:
        tr_vals = set(train_df[col].dropna().astype(str)) - {""}
        ev_series = eval_df[col].dropna().astype(str)
        ev_vals = set(ev_series) - {""}
        shared = tr_vals & ev_vals
        pct_rows = float(100.0 * eval_df[col].isin(shared).sum() / n_eval)
        out[col] = {"shared_unique": len(shared), "eval_rows_sharing_pct": round(pct_rows, 3)}

    # Near-identical multi-ingredient skeleton overlap (skeleton length >= 20)
    tr_skel = set(train_df.loc[train_df["ingr_skeleton"].str.len() >= 20, "ingr_skeleton"])
    ev_skel_mask = eval_df["ingr_skeleton"].str.len() >= 20
    ev_skel_shared = tr_skel & set(eval_df.loc[ev_skel_mask, "ingr_skeleton"])
    pct_skel = float(100.0 * eval_df.loc[ev_skel_mask, "ingr_skeleton"].isin(ev_skel_shared).sum() / n_eval)
    out["near_identical_ingr_skeleton_ge20"] = {
        "shared_unique": len(ev_skel_shared),
        "eval_rows_sharing_pct": round(pct_skel, 3),
    }

    # Exact (product_name_clean, brands_clean) overlap
    tr_nb = set(
        (train_df["product_name_clean"] + "||" + train_df["brands_clean"])[
            (train_df["product_name_clean"] != "") & (train_df["brands_clean"] != "")
        ]
    )
    ev_nb_series = eval_df["product_name_clean"] + "||" + eval_df["brands_clean"]
    ev_nb_mask = (eval_df["product_name_clean"] != "") & (eval_df["brands_clean"] != "")
    shared_nb = tr_nb & set(ev_nb_series[ev_nb_mask])
    pct_nb = float(100.0 * ev_nb_series[ev_nb_mask].isin(shared_nb).sum() / n_eval)
    out["product_name_plus_brand"] = {
        "shared_unique": len(shared_nb),
        "eval_rows_sharing_pct": round(pct_nb, 3),
    }
    return out


def clean_and_split(
    parquet_path: Path = EXTRACTED_PARQUET,
    out_dir: Path = PROCESSED_DIR,
    bench_train_size: int = 70_000,
    bench_val_size: int = 10_000,
    bench_test_size: int = 20_000,
    random_state: int = 2026,
) -> dict[str, Any]:
    """Clean extracted dataset, compare grouping strategies, and build fresh untouched 70/10/20 splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path)
    raw_count = len(df)

    # 1. Deduplicate exact barcodes
    df["_non_null_score"] = df.notna().sum(axis=1)
    df = df.sort_values(["code", "_non_null_score"], ascending=[True, False])
    df = df.drop_duplicates(subset=["code"], keep="first").drop(columns=["_non_null_score"])
    after_code_dedup = len(df)

    # 2. Normalize text columns (with HTML stripping) and ingredient near-duplicate skeletons
    df["product_name_clean"] = normalize_text(df["product_name"])
    df["generic_name_clean"] = normalize_text(df["generic_name"])
    df["ingredients_text_clean"] = normalize_text(df["ingredients_text"])
    df["brands_clean"] = normalize_text(df["brands"])
    df["ingr_skeleton"] = build_ingredient_skeleton(df["ingredients_text_clean"])

    # 3. Quarantine contradictory (name, ingredients) clones carrying >1 distinct NOVA label
    both_non_empty = (df["product_name_clean"] != "") & (df["ingredients_text_clean"] != "")
    pair_nova_n = (
        df.loc[both_non_empty]
        .groupby(["product_name_clean", "ingredients_text_clean"])["nova_group"]
        .transform("nunique")
    )
    contradictory_mask = pd.Series(False, index=df.index)
    contradictory_mask.loc[both_non_empty] = pair_nova_n > 1
    contradictory_rows = int(contradictory_mask.sum())
    if contradictory_rows > 0:
        df.loc[contradictory_mask, ["code", "product_name_clean", "ingredients_text_clean", "nova_group"]].head(200).to_csv(
            out_dir / "contradictory_clones_sample.csv", index=False
        )
    df = df.loc[~contradictory_mask].reset_index(drop=True)

    both_non_empty_clean = (df["product_name_clean"] != "") & (df["ingredients_text_clean"] != "")
    dup_mask = both_non_empty_clean & df.duplicated(
        subset=["product_name_clean", "ingredients_text_clean", "nova_group"],
        keep="first",
    )
    consistent_clones_removed = int(dup_mask.sum())
    df = df.loc[~dup_mask].reset_index(drop=True)
    after_clone_dedup = len(df)

    # 4. Sanitize physically impossible & inconsistent nutrition values
    outlier_replaced: dict[str, int] = {}
    for col in [c for c in NUTRITION_100G_COLS if c != "energy_kcal_100g"]:
        invalid = (df[col] < 0) | (df[col] > 100)
        outlier_replaced[col] = int(invalid.sum())
        df.loc[invalid, col] = np.nan

    invalid_kcal = (df["energy_kcal_100g"] < 0) | (df["energy_kcal_100g"] > 900)
    outlier_replaced["energy_kcal_100g_gt900_or_lt0"] = int(invalid_kcal.sum())
    df.loc[invalid_kcal, "energy_kcal_100g"] = np.nan

    sugars_gt_carbs = df["sugars_100g"] > (df["carbohydrates_100g"] + 0.5)
    outlier_replaced["sugars_gt_carbs"] = int(sugars_gt_carbs.sum())
    df.loc[sugars_gt_carbs, "sugars_100g"] = np.nan

    sat_gt_fat = df["saturated_fat_100g"] > (df["fat_100g"] + 0.5)
    outlier_replaced["sat_fat_gt_fat"] = int(sat_gt_fat.sum())
    df.loc[sat_gt_fat, "saturated_fat_100g"] = np.nan

    salt_from_na = df["salt_100g"].isna() & df["sodium_100g"].notna()
    df.loc[salt_from_na, "salt_100g"] = (df.loc[salt_from_na, "sodium_100g"] * 2.5).clip(upper=100)

    # 5. Missingness indicators & additive confirmation flags
    df["has_ingredients_text"] = (df["ingredients_text_clean"] != "").astype(np.int8)
    df["has_product_name"] = (df["product_name_clean"] != "").astype(np.int8)
    df["has_categories"] = df["categories_tags"].apply(_has_non_empty_list).astype(np.int8)
    df["has_countries"] = df["countries_tags"].apply(_has_non_empty_list).astype(np.int8)
    df["has_brands"] = (df["brands_clean"] != "").astype(np.int8)
    df["has_nutrition"] = df[
        ["energy_kcal_100g", "fat_100g", "carbohydrates_100g", "proteins_100g", "salt_100g"]
    ].notna().any(axis=1).astype(np.int8)

    df["additives_tag_count"] = df["additives_tags"].apply(
        lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0
    ).astype(np.int32)
    df["additives_known_zero"] = (
        (df["has_ingredients_text"] == 1) & (df["additives_tag_count"] == 0)
    ).astype(np.int8)
    df["additives_unknown"] = (
        (df["has_ingredients_text"] == 0) & (df["additives_tag_count"] == 0)
    ).astype(np.int8)

    drop_oracle_cols = [
        "known_ingredients_n",
        "unknown_ingredients_n",
        "ingredients_from_palm_oil_n",
        "with_sweeteners",
        "with_non_nutritive_sweeteners",
        "popularity_key",
        "scans_n",
    ]
    existing_drop = [c for c in drop_oracle_cols if c in df.columns]
    df = df.drop(columns=existing_drop)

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

    # 6. Compare alternative grouping strategies before finalizing split_group_id
    has_nb = (df["product_name_clean"] != "") & (df["brands_clean"] != "")
    has_n = df["product_name_clean"] != ""
    nb_hash = (df["product_name_clean"] + "||" + df["brands_clean"]).map(_stable_hash)
    name_hash = df["product_name_clean"].map(_stable_hash)

    g_strat1 = np.where(
        df["ingredients_text_clean"].str.len() >= 12,
        "ingr_" + df["ingredients_text_clean"].map(_stable_hash),
        np.where(has_n, "name_" + name_hash, "code_" + df["code"].astype(str)),
    )
    g_strat2 = np.where(
        df["ingredients_text_clean"].str.len() >= 20,
        "ingr_" + df["ingredients_text_clean"].map(_stable_hash),
        np.where(has_nb, "nb_" + nb_hash, np.where(has_n, "name_" + name_hash, "code_" + df["code"].astype(str))),
    )
    # Strategy 3 (Selected): near-duplicate ingredient skeleton (>=20 chars) else (name, brand) else name else code
    g_strat3 = np.where(
        df["ingr_skeleton"].str.len() >= 20,
        "skel_" + df["ingr_skeleton"].map(_stable_hash),
        np.where(has_nb, "nb_" + nb_hash, np.where(has_n, "name_" + name_hash, "code_" + df["code"].astype(str))),
    )

    strat_rows = []
    for s_name, g_arr in [
        ("Strategy 1: Exact Ingr(>=12) else Name", g_strat1),
        ("Strategy 2: Exact Ingr(>=20) else Name+Brand", g_strat2),
        ("Strategy 3 (Selected): Near-Dup Ingr Skeleton(>=20) else Name+Brand", g_strat3),
    ]:
        vc = pd.Series(g_arr).value_counts()
        strat_rows.append(
            {
                "strategy": s_name,
                "total_groups": int(len(vc)),
                "max_group_size": int(vc.max()),
                "p99_group_size": float(vc.quantile(0.99)),
                "groups_gt_100_rows": int((vc > 100).sum()),
            }
        )
    pd.DataFrame(strat_rows).to_csv(out_dir / "grouping_strategy_comparison.csv", index=False)

    df["split_group_id"] = g_strat3
    grp_sizes = df["split_group_id"].value_counts()

    # 7. Fresh 10-fold StratifiedGroupKFold (seed=2026) -> 70% train / 10% val / 20% untouched test
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=random_state)
    y = df["nova_group"].to_numpy()
    groups = df["split_group_id"].to_numpy()

    fold_indices = list(sgkf.split(df, y, groups))
    test_idx = np.concatenate([fold_indices[0][1], fold_indices[1][1]])
    val_idx = fold_indices[2][1]
    train_idx = np.concatenate([fold_indices[k][1] for k in range(3, 10)])

    train_full = df.iloc[train_idx].reset_index(drop=True)
    val_full = df.iloc[val_idx].reset_index(drop=True)
    test_full = df.iloc[test_idx].reset_index(drop=True)

    full_overlap_train_test = compute_overlap_diagnostics(train_full, test_full)
    full_overlap_train_val = compute_overlap_diagnostics(train_full, val_full)
    assert full_overlap_train_test["code"]["shared_unique"] == 0
    assert full_overlap_train_test["split_group_id"]["shared_unique"] == 0
    assert full_overlap_train_test["near_identical_ingr_skeleton_ge20"]["shared_unique"] == 0

    train_full.to_parquet(out_dir / "train_full.parquet", index=False)
    val_full.to_parquet(out_dir / "val_full.parquet", index=False)
    test_full.to_parquet(out_dir / "test_full.parquet", index=False)

    # 8. Group-preserving stratified benchmark subsets (70k / 10k / 20k)
    train_bench = _sample_by_groups(train_full, bench_train_size, random_state)
    val_bench = _sample_by_groups(val_full, bench_val_size, random_state + 1)
    test_bench = _sample_by_groups(test_full, bench_test_size, random_state + 2)

    bench_overlap_train_test = compute_overlap_diagnostics(train_bench, test_bench)
    bench_overlap_train_val = compute_overlap_diagnostics(train_bench, val_bench)

    train_bench.to_parquet(out_dir / "train_bench.parquet", index=False)
    val_bench.to_parquet(out_dir / "val_bench.parquet", index=False)
    test_bench.to_parquet(out_dir / "test_bench.parquet", index=False)

    summary = {
        "random_state": int(random_state),
        "raw_valid_rows": int(raw_count),
        "after_barcode_dedup": int(after_code_dedup),
        "contradictory_clone_rows_removed": contradictory_rows,
        "consistent_clones_removed": consistent_clones_removed,
        "after_clone_dedup": int(after_clone_dedup),
        "oracle_columns_dropped": existing_drop,
        "outliers_set_to_nan": outlier_replaced,
        "total_groups": int(len(grp_sizes)),
        "max_group_size": int(grp_sizes.max()),
        "group_size_p99": float(grp_sizes.quantile(0.99)),
        "train_full_rows": int(len(train_full)),
        "val_full_rows": int(len(val_full)),
        "test_full_rows": int(len(test_full)),
        "train_full_nova_pct": (train_full["nova_group"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict(),
        "val_full_nova_pct": (val_full["nova_group"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict(),
        "test_full_nova_pct": (test_full["nova_group"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict(),
        "full_overlap_train_vs_test": full_overlap_train_test,
        "full_overlap_train_vs_val": full_overlap_train_val,
        "bench_overlap_train_vs_test": bench_overlap_train_test,
        "bench_overlap_train_vs_val": bench_overlap_train_val,
        "train_bench_rows": int(len(train_bench)),
        "val_bench_rows": int(len(val_bench)),
        "test_bench_rows": int(len(test_bench)),
        "train_bench_nova_counts": train_bench["nova_group"].value_counts().sort_index().to_dict(),
        "val_bench_nova_counts": val_bench["nova_group"].value_counts().sort_index().to_dict(),
        "test_bench_nova_counts": test_bench["nova_group"].value_counts().sort_index().to_dict(),
    }

    with open(out_dir / "stage3_preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary
