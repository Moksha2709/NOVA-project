"""Execute Stage 1: Inspect raw food.parquet and extract valid NOVA (1-4) products."""

from pathlib import Path
from src.data_loader import (
    RAW_PARQUET_PATH,
    PROCESSED_DIR,
    extract_valid_nova_dataset,
    inspect_raw_dataset,
    save_stage1_summary,
)


def main() -> None:
    print("Inspecting raw dataset:", RAW_PARQUET_PATH)
    summary = inspect_raw_dataset(RAW_PARQUET_PATH)
    save_stage1_summary(summary, PROCESSED_DIR / "stage1_summary.json")
    print(f"Total rows: {summary['total_rows']:,}")
    print(f"Valid NOVA (1-4) rows: {summary['valid_nova_rows']:,}")
    print(f"Unique valid barcodes: {summary['unique_valid_codes']:,}")
    print("NOVA distribution (raw):")
    for rec in summary["nova_distribution_raw"]:
        print(f"  nova_group={rec['nova_group']}: {rec['cnt']:,}")

    out_path = extract_valid_nova_dataset(
        RAW_PARQUET_PATH,
        PROCESSED_DIR / "nova_valid_products.parquet",
    )
    print(f"Extracted compact valid NOVA dataset to: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
