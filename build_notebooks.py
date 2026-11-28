"""Generate modular Jupyter notebooks for Stages 1-8 in notebooks/ using nbformat."""

from pathlib import Path
import nbformat as nbf


def _make_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.cells = [
        nbf.v4.new_markdown_cell(content) if kind == "md" else nbf.v4.new_code_cell(content)
        for kind, content in cells
    ]
    return nb


def main() -> None:
    nb_dir = Path("notebooks")
    nb_dir.mkdir(parents=True, exist_ok=True)

    notebooks = {
        "01_data_exploration.ipynb": [
            ("md", "# Stage 1 & 2: Dataset Collection & Exploratory Data Analysis\n\nLoads `data/raw/food.parquet` via DuckDB (`4,807,583` rows, `111` columns), extracts valid NOVA (1–4) products, and runs comprehensive EDA including missingness-by-NOVA and label reliability diagnostics."),
            ("code", "import sys; sys.path.append('..')\nfrom src.data_loader import inspect_raw_dataset, extract_valid_nova_dataset\nfrom src.eda import run_eda\n\nsummary = inspect_raw_dataset()\nprint('Total raw rows:', summary['total_rows'])\nprint('Valid NOVA rows:', summary['valid_nova_rows'])"),
            ("code", "extract_valid_nova_dataset()\neda_summary = run_eda()\nprint('NOVA distribution (%):', eda_summary['nova_pct'])\nprint('Missingness (%):', eda_summary['missing_pct'])"),
        ],
        "02_preprocessing.ipynb": [
            ("md", "# Stage 3 (Audited): Cleaning, HTML Stripping, Clone Quarantine & 70/10/20 Group Split\n\nStrips HTML markup (`<span class=\"allergen\">`), removes duplicate barcodes, quarantines contradictory `(name, ingredients)` clones (`3,002` rows), sanitizes nutrition consistency errors, drops DB parser-oracle fields, and creates a group-preserving 70/10/20 `StratifiedGroupKFold` split (`0` shared barcodes or groups)."),
            ("code", "import sys; sys.path.append('..')\nfrom src.preprocessing import clean_and_split\n\nprep_summary = clean_and_split()\nfor k, v in prep_summary.items():\n    print(f'{k}: {v}')"),
        ],
        "03_feature_engineering.ipynb": [
            ("md", "# Stage 4 (Audited): Leakage-Free Packaging Feature Engineering\n\nImplements an sklearn-compatible `PackagingFeatureExtractor` supporting `strict_packaging` (195 features: nutrition, raw HTML-cleaned ingredients, additive signals), `packaging_plus_category` (279 features), and `extended_metadata` (345 features)."),
            ("code", "import sys; sys.path.append('..')\nfrom src.feature_engineering import build_benchmark_features\n\nfe_info = build_benchmark_features()\nprint(fe_info)"),
        ],
        "04_model_benchmarking.ipynb": [
            ("md", "# Stages 5–7 (Audited): Fold-Wise Leak-Free CV Benchmarking, Imbalance & Calibration\n\nRuns 3-fold `StratifiedGroupKFold` CV with `PackagingFeatureExtractor` fitted inside each fold across all 10 mandatory models (`strict_packaging`), compares class imbalance strategies on `val_bench`, compares Strict vs Extended regimes, plots ROC/PR and calibration curves, and verifies full-scale `1.08M` performance."),
            ("code", "import sys; sys.path.append('..')\nfrom src.models import run_benchmark_suite\n\nmetrics_df = run_benchmark_suite()\nmetrics_df[['model', 'feature_regime', 'accuracy', 'macro_f1', 'weighted_f1', 'roc_auc_ovr_macro', 'brier_score', 'train_time_sec', 'inference_time_sec']]"),
        ],
        "05_extra_analysis.ipynb": [
            ("md", "# Stage 8 (Audited): Modality Recovery, Ablation, SHAP, Leak-Free 2D Separation & Subgroup Robustness\n\nRuns `E1–E10` modality recovery, strict/extended ablation, SHAP interpretation on `strict_packaging`, error analysis, train-fitted 2D PCA/t-SNE projections, and subgroup robustness across languages, countries, ingredient completeness, and unseen brands."),
            ("code", "import sys; sys.path.append('..')\nimport pandas as pd\nfrom src.extra_analysis import run_extra_analysis\n\nextra = run_extra_analysis()\nablation = pd.read_csv('../results/ablation_results.csv')\nrobust = pd.read_csv('../results/robustness_subgroups.csv')\ndisplay(ablation)\ndisplay(robust)"),
        ],
    }

    for fname, cells in notebooks.items():
        nb = _make_nb(cells)
        with open(nb_dir / fname, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print("Created", nb_dir / fname)


if __name__ == "__main__":
    main()
