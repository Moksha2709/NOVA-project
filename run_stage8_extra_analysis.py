"""Execute Stage 8: Information recovery, ablation, SHAP, error analysis, and 2D visualizations."""

from src.extra_analysis import run_extra_analysis


def main() -> None:
    out = run_extra_analysis()
    print("=== STAGE 8 EXTRA ANALYSIS SUMMARY ===")
    print("Ablation experiments run:", out["ablation_experiments"])
    print("2D PCA explained variance (%):", out["pca_2d_explained_var_pct"])
    print("Error summary:", out["error_summary"])


if __name__ == "__main__":
    main()
