"""Stage 1: Data loading and DuckDB-backed inspection/extraction for Open Food Facts food.parquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

RAW_PARQUET_PATH = Path("data/raw/food.parquet")
PROCESSED_DIR = Path("data/processed")

# Key nutrition fields typically printed on food packaging (per 100g/100ml)
NUTRIMENT_KEYS = [
    "energy-kcal",
    "fat",
    "saturated-fat",
    "carbohydrates",
    "sugars",
    "fiber",
    "proteins",
    "salt",
    "sodium",
]


def get_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection configured for local Parquet queries."""
    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")
    return con


def inspect_raw_dataset(parquet_path: Path = RAW_PARQUET_PATH) -> dict[str, Any]:
    """Compute Stage 1 summary statistics directly on the raw Parquet file via DuckDB."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {parquet_path}")

    p = str(parquet_path).replace("\\", "/")
    con = get_duckdb_connection()

    total_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchone()[0]
    nova_dist = con.execute(
        f"""
        SELECT nova_group, COUNT(*) AS cnt
        FROM read_parquet('{p}')
        GROUP BY nova_group
        ORDER BY nova_group NULLS LAST
        """
    ).fetchdf()

    valid_rows = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet('{p}')
        WHERE nova_group IN (1, 2, 3, 4)
        """
    ).fetchone()[0]

    unique_codes_valid = con.execute(
        f"""
        SELECT COUNT(DISTINCT code) FROM read_parquet('{p}')
        WHERE nova_group IN (1, 2, 3, 4) AND code IS NOT NULL
        """
    ).fetchone()[0]

    schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p}')").fetchdf()

    summary = {
        "file_path": str(parquet_path),
        "file_size_bytes": parquet_path.stat().st_size,
        "total_rows": int(total_rows),
        "valid_nova_rows": int(valid_rows),
        "unique_valid_codes": int(unique_codes_valid),
        "num_columns": int(len(schema_df)),
        "nova_distribution_raw": nova_dist.to_dict(orient="records"),
    }
    return summary


def extract_valid_nova_dataset(
    parquet_path: Path = RAW_PARQUET_PATH,
    output_path: Path = PROCESSED_DIR / "nova_valid_products.parquet",
) -> Path:
    """Extract packaging-only columns and valid NOVA (1-4) rows using DuckDB into a compact Parquet file.

    Excludes images, edit logs, nutriscore/ecoscore, nova_groups_tags, states_tags,
    misc_tags, and other database-derived or target-leaking metadata.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {parquet_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    p = str(parquet_path).replace("\\", "/")
    out = str(output_path).replace("\\", "/")

    con = get_duckdb_connection()
    query = f"""
    COPY (
        SELECT
            code,
            CAST(nova_group AS INTEGER) AS nova_group,
            lang,
            -- Prefer English text, otherwise fall back to primary language or first available entry
            COALESCE(
                list_extract(list_filter(product_name, lambda x: x.lang = 'en'), 1)."text",
                list_extract(list_filter(product_name, lambda x: x.lang = lang), 1)."text",
                list_extract(product_name, 1)."text"
            ) AS product_name,
            COALESCE(
                list_extract(list_filter(generic_name, lambda x: x.lang = 'en'), 1)."text",
                list_extract(list_filter(generic_name, lambda x: x.lang = lang), 1)."text",
                list_extract(generic_name, 1)."text"
            ) AS generic_name,
            COALESCE(
                list_extract(list_filter(ingredients_text, lambda x: x.lang = 'en'), 1)."text",
                list_extract(list_filter(ingredients_text, lambda x: x.lang = lang), 1)."text",
                list_extract(ingredients_text, 1)."text"
            ) AS ingredients_text,
            ingredients_tags,
            ingredients_n,
            known_ingredients_n,
            unknown_ingredients_n,
            ingredients_from_palm_oil_n,
            additives_n,
            additives_tags,
            categories_tags,
            categories,
            countries_tags,
            main_countries_tags,
            brands,
            brands_tags,
            labels_tags,
            allergens_tags,
            traces_tags,
            packaging_tags,
            quantity,
            serving_size,
            no_nutrition_data,
            with_sweeteners,
            with_non_nutritive_sweeteners,
            popularity_key,
            scans_n,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'energy-kcal'), 1)."100g" AS energy_kcal_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'fat'), 1)."100g" AS fat_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'saturated-fat'), 1)."100g" AS saturated_fat_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'carbohydrates'), 1)."100g" AS carbohydrates_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'sugars'), 1)."100g" AS sugars_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'fiber'), 1)."100g" AS fiber_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'proteins'), 1)."100g" AS proteins_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'salt'), 1)."100g" AS salt_100g,
            list_extract(list_filter(nutriments, lambda x: x."name" = 'sodium'), 1)."100g" AS sodium_100g
        FROM read_parquet('{p}')
        WHERE nova_group IN (1, 2, 3, 4)
    ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    con.execute(query)
    return output_path


def save_stage1_summary(summary: dict[str, Any], out_path: Path = PROCESSED_DIR / "stage1_summary.json") -> None:
    """Save Stage 1 dataset inspection summary as JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
