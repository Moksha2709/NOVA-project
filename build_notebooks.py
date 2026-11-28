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
            ("md", "# Stage 1 & 2: Dataset Collection & Exploratory Data Analysis\n\nLoads `data/raw/food.parquet` via DuckDB, extracts valid NOVA (1–4) products with packaging-only fields, and runs comprehensive EDA."),
            ("code", "import sys; sys.path.append('..')\nfrom src.data_loader import inspect_raw_dataset, extract_valid_nova_dataset\nfrom src.eda import run_eda\n\nsummary = inspect_raw_dataset()\nprint('Total raw rows:', summary['total_rows'])\nprint('Valid NOVA rows:', summary['valid_nova_rows'])"),
            ("code", "extract_valid_nova_dataset()\neda_summary = run_eda()\nprint('NOVA distribution (%):', eda_summary['nova_pct'])\nprint('Missingness (%):', eda_summary['missing_pct'])"),
        ],
        "02_preprocessing.ipynb": [
            ("md", "# Stage 3: Data Cleaning, Deduplication & Leakage-Safe Splitting\n\nDeduplicates barcodes and exact product clones, sanitizes physically impossible nutrition outliers, structures missingness flags, and creates a `StratifiedGroupKFold` 80/20 split."),
            ("code", "import sys; sys.path.append('..')\nfrom src.preprocessing import clean_and_split\n\nprep_summary = clean_and_split()\nfor k, v in prep_summary.items():\n    print(f'{k}: {v}')"),
        ],
        "03_feature_engineering.ipynb": [
            ("md", "# Stage 4: Packaging Feature Engineering\n\nFits all statistics, vocabularies, and TF-IDF models strictly on the training split and constructs 356 features across five packaging modalities: `nutrition`, `additives`, `ingredients`, `categories`, and `metadata`."),
            ("code", "import sys; sys.path.append('..')\nfrom src.feature_engineering import build_benchmark_features\n\nfe_info = build_benchmark_features()\nprint(fe_info)"),
        ],
        "04_model_benchmarking.ipynb": [
            ("md", "# Stages 5–7: Baseline, Tuning & Multi-Model Benchmarking\n\nBenchmarks Majority Baseline, Tuned Decision Tree, Tuned Random Forest, Logistic Regression (with vs without PCA + explained variance), AdaBoost, Gradient Boosting (sklearn), XGBoost, LightGBM, and CatBoost, plus full 1.08M-row verification."),
            ("code", "import sys; sys.path.append('..')\nimport pandas as pd\nfrom src.models import run_benchmark_suite\n\nmetrics_df = run_benchmark_suite()\nmetrics_df[['model', 'accuracy', 'macro_f1', 'weighted_f1', 'roc_auc_ovr_macro', 'train_time_sec', 'inference_time_sec']]"),
        ],
        "05_extra_analysis.ipynb": [
            ("md", "# Stage 8: Information Recovery, Ablation, SHAP, Error Analysis & 2D Separation\n\nQuantifies how much of ultra-processed (NOVA 4) and overall NOVA classification is recoverable from each packaging modality, inspects SHAP values, analyzes misclassifications, and projects products into 2D PCA/t-SNE space."),
            ("code", "import sys; sys.path.append('..')\nimport pandas as pd\nfrom src.extra_analysis import run_extra_analysis\n\nextra = run_extra_analysis()\nablation = pd.read_csv('../results/ablation_results.csv')\nablation"),
        ],
    }

    for fname, cells in notebooks.items():
        nb = _make_nb(cells)
        with open(nb_dir / fname, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print("Created", nb_dir / fname)


if __name__ == "__main__":
    main()
