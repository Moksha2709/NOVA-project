"""Execute Stage 2: Exploratory Data Analysis (EDA)."""

import json
from src.eda import run_eda


def main() -> None:
    summary = run_eda()
    print("=== STAGE 2 EDA SUMMARY ===")
    print(f"Rows analyzed: {summary['n_rows']:,}")
    print("NOVA distribution (%):", summary["nova_pct"])
    print("Duplicate barcodes:", summary["duplicate_barcodes"])
    print("Duplicate non-empty ingredients_text:", summary["duplicate_nonempty_ingredients_text"])
    print("Duplicate (product_name, ingredients_text):", summary["duplicate_name_plus_ingredients"])
    print("Top languages:", list(summary["top_languages"].items())[:8])
    print("Missingness (%):", summary["missing_pct"])
    print("Label reliability diagnostics:", summary["label_reliability_diagnostics"])
    print("Saved full EDA report to data/processed/eda_summary.json and plots to results/plots/")


if __name__ == "__main__":
    main()
