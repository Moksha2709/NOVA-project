# How Processed Is This Food? — NOVA Group Prediction (Audited & Improved)

Multi-class machine learning system to predict the **NOVA food processing group (1–4)** of packaged food products from packaging information using the Open Food Facts database. Following a comprehensive two-round scientific audit ([AUDIT_REPORT.md](AUDIT_REPORT.md), [SECOND_AUDIT_REPORT.md](SECOND_AUDIT_REPORT.md)) and legitimate accuracy improvement implementation ([ACCURACY_IMPROVEMENT_PLAN.md](ACCURACY_IMPROVEMENT_PLAN.md)), the pipeline uses:
- **`raw_text_packaging`** (`278` features): nutrition panel with culinary single-macro flags, HTML-cleaned raw ingredients text, spelled-out additive synonyms & ultra-processing markers, ingredient nesting complexity, and culinary keyword fallback.
- **`strict_packaging`** (`289` features): adds OFF-parsed `additives_tags`.
- **`packaging_plus_category`** (`373` features): adds clean categories and countries.
- **`extended_metadata`** (`439` features): adds clean brand, name, and language features.
- **Validation-selected best model protocol**: Model selection, tuning, and probability calibration are fitted strictly on the **validation partition** (`val_bench`, 10,000 products), and tested exactly once on the **untouched test partition** (`test_bench`, 20,000 products) with zero leakage.

## Project Status

| Stage / Phase | Description | Status | Notes |
| ----- | ----------- | ------ | ----- |
| Stage 1 | Dataset Collection & Inspection | Completed | Downloaded `food.parquet` (7.18 GiB, `4,807,583` rows, `111` columns); extracted `1,120,043` valid NOVA (1–4) rows |
| Stage 2 | Exploratory Data Analysis (EDA) | Completed | Analyzed class imbalance, multilingual distribution, missingness by NOVA, outliers, correlations, and label reliability |
| Stage 3 (Audited) | Cleaning, Deduplication & 70/10/20 Split | Completed | Stripped HTML markup; quarantined `3,002` contradictory clone rows; removed `39,771` consistent clones (`1,077,249` clean rows); dropped 7 DB parser-oracle fields; `754,073` train / `107,725` val / `215,451` test (`0` shared barcodes/groups/skeletons) |
| Stage 4 (Audited) | Enhanced Packaging Feature Engineering | Completed | `raw_text_packaging` (`278` feats), `strict_packaging` (`289` feats), `packaging_plus_category` (`373` feats), `extended_metadata` (`439` feats) with explicit provenance export |
| Stages 5–7 (Audited) | Benchmarking, Validation Selection & Ensemble | Completed | Benchmarked all 10 models + validation-weighted Soft-Voting Ensemble; validation calibration; 4-way regime comparison; full-scale `1.08M` verification |
| Stage 8 (Audited) | Extra Analysis, SHAP & Robustness | Completed | Fixed-configuration & validation-tuned ablations, SHAP explanations, error analysis, out-of-sample 2D PCA/LDA and test t-SNE |
| Stage 9 (Audited) | Final Report, Tests & Deliverables | Completed | Generated [Final_Report.pdf](Final_Report.pdf), [SECOND_AUDIT_REPORT.md](SECOND_AUDIT_REPORT.md), [ACCURACY_IMPROVEMENT_PLAN.md](ACCURACY_IMPROVEMENT_PLAN.md), `11/11` test suite, notebooks, and final `README.md` |

## Pre-Audit vs. Improved Results Comparison

| Pipeline Version | Model | Accuracy | Macro F1 | Key Methodological Difference |
| --- | --- | --- | --- | --- |
| Pre-Audit Original (356 feats, 80/20) | LightGBM | 0.9588 | 0.9518 | Exploratory: HTML `<span>` tags, OFF parser flags, `en:nutriscore`, brands/names, pre-CV extractor fitting |
| Round-1 Audited (195 feats, 70/10/20) | LightGBM | 0.9384 | 0.9113 | Exploratory: best model selected on round-1 test split; used OFF `additives_tags` |
| Round-2 Raw-Text Baseline (171 feats) | XGBoost | 0.9261 | 0.8943 | Clean raw-text packaging without OFF parser tags (honest baseline) |
| **Improved Raw-Text Packaging (278 feats, Val-Selected)** | **Ensemble (Soft-Voting)** | **0.9307** | **0.9013** | **Val-selected best model** (Val Macro F1 = 0.9092); additive synonyms, culinary fallback, complexity |
| **Improved Raw-Text Packaging (278 feats)** | **XGBoost** | **0.9312** | **0.9036** | Pure raw text/nutrition packaging; zero OFF parser tags |
| **Improved Strict Packaging (289 feats)** | **LightGBM** | **0.9384** | **0.9113** | Pure packaging + OFF confirmed E-number tags |
| **Improved Packaging+Category (373 feats)** | **LightGBM** | **0.9547** | **0.9471** | Packaging + clean category & country tags |
| **Improved Extended Metadata (439 feats)** | **LightGBM** | **0.9566** | **0.9502** | Full metadata (clean name, brand, language, labels) |
| **Improved Full 1.08M Strict Packaging** | **LightGBM** | **0.9502** | **0.9309** | Full `754,073` train / `215,451` test (`strict_packaging`) |
| **Improved Full 1.08M Extended Metadata** | **LightGBM** | **0.9517** | **0.9349** | Full `754,073` train / `215,451` test (`extended_metadata`) |

## Benchmark Results (`raw_text_packaging`, 20,000 Untouched Test Products)

| Model | Accuracy | Macro F1 | Weighted F1 | OVR ROC-AUC | Brier | Train (s) | Infer (s) |
| ----- | -------- | -------- | ----------- | ----------- | ----- | --------- | --------- |
| **Ensemble (Soft-Voting)** | **0.9307** | **0.9013** | **0.9311** | **0.9880** | **0.1000** | 103.72 | 1.462 |
| **XGBoost** | **0.9312** | **0.9036** | **0.9315** | **0.9887** | **0.0994** | 38.22 | 0.112 |
| LightGBM | 0.9292 | 0.8994 | 0.9299 | 0.9881 | 0.1097 | 33.78 | 1.103 |
| Random Forest (Tuned) | 0.9237 | 0.8931 | 0.9238 | 0.9849 | 0.1130 | 4.85 | 0.223 |
| CatBoost | 0.9229 | 0.8928 | 0.9230 | 0.9860 | 0.1115 | 26.88 | 0.025 |
| Gradient Boosting (sklearn) | 0.9154 | 0.8810 | 0.9155 | 0.9839 | 0.1191 | 84.68 | 0.458 |
| Logistic Regression (No PCA) | 0.9097 | 0.8716 | 0.9106 | 0.9818 | 0.1191 | 3.72 | 0.021 |
| PCA (95% Var) + Logistic Regression | 0.9083 | 0.8694 | 0.9092 | 0.9806 | 0.1212 | 3.97 | 0.036 |
| Decision Tree (Tuned) | 0.9052 | 0.8677 | 0.9062 | 0.9720 | 0.1372 | 1.82 | 0.005 |
| AdaBoost | 0.8958 | 0.8591 | 0.8964 | 0.9669 | 0.6997 | 63.08 | 0.560 |
| Majority Baseline | 0.6536 | 0.1976 | 0.5167 | 0.5000 | 0.6928 | 0.00 | 0.000 |

## Audited Stage 8 Key Findings

- **Modality Recovery (LightGBM, Macro F1 / NOVA 4 F1):** `E1: Nutrition Only` (`0.6847` / `0.8561`), `E2: Categories Only` (`0.6890` / `0.8486`), `E3: Ingredients Only` (`0.8494` / `0.9525`), `E4: Additives Only` (`0.5518` / `0.8859`), `E6: Ingredients + Additives` (`0.8696` / `0.9673`), `E7: Strict Packaging` (`0.9113` / `0.9689`), `E9: Packaging + Categories + Countries` (`0.9463` / `0.9723`), `E10: Extended Metadata` (`0.9456` / `0.9717`).
- **Strict Packaging Ablation (vs `0.9113`):** Removing `Ingredients` causes `-0.0928` Macro F1 (`0.8185`), removing `Nutrition` causes `-0.0417` (`0.8696`), and removing `Additives` causes `-0.0139` (`0.8974`).
- **Missing-Ingredients Subgroup Effect:** On the `Complete-Ingredients` subgroup (`has_ingredients_text=1`, `19,090` rows), `strict_packaging` achieves `Macro F1 = 0.8892` (`Accuracy = 0.9388`). On `has_ingredients_text=0` (`909` rows), `strict_packaging` gets `0.7578` while `extended_metadata` gets `1.0000` due to category/name resolution of unlabelled NOVA 1/2 oils and honeys.
- **Language & Unseen-Brand Generalization:** Strict Macro F1 is `0.9315` (FR), `0.9208` (EN), `0.9154` (IT), `0.8796` (ES), `0.8744` (DE), and `0.7888` on other languages; on unseen brands vs seen brands, Strict Macro F1 is `0.8958` vs `0.9135`.
- **Top Strict Packaging SHAP Drivers:** `ingredient_comma_count`, `kw_flavouring`, `additives_tag_count`, `ingredient_text_len`, `has_ingredients_text`, `has_thickener_stabilizer_additive`, `kw_salt`, `kw_sugar_syrup`, `salt_100g`, and `has_emulsifier_additive`.

## Dataset Source & Citation

- **Source:** Open Food Facts Product Database on Hugging Face (`openfoodfacts/product-database`, `food.parquet`)
- **URL:** `https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet?download=true`
- **Download Date:** 2026-11-28 | **Size:** 7.72 GB (`7,716,177,869` bytes) | **License:** Open Database License (ODbL)

## Project Structure

```text
c:\mlproject\
├── data/
│   ├── raw/                  # Original downloaded food.parquet (gitignored)
│   └── processed/            # Cleaned splits, feature artifacts & JSON summaries
├── notebooks/                # Modular stagewise Jupyter notebooks (01–05)
├── src/                      # Modular Python pipeline
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── extra_analysis.py
│   └── report_generator.py
├── tests/
│   └── test_pipeline.py      # Automated anti-leakage & integrity test suite (9 tests)
├── results/
│   ├── metrics.csv
│   ├── metrics_with_full_scale.csv
│   ├── regime_comparison.csv
│   ├── imbalance_comparison.csv
│   ├── old_vs_corrected_comparison.csv
│   ├── model_efficiency.csv
│   ├── ablation_results.csv
│   ├── robustness_subgroups.csv
│   ├── confusion_matrices/
│   ├── plots/
│   └── best_model/
├── AUDIT_REPORT.md
├── Final_Report.pdf
├── README.md
└── requirements.txt
```

## Environment & Execution Instructions

Python 3.14+ (`C:\Users\moksh\AppData\Local\Python\bin\python.exe`). Install dependencies:

```bash
pip install -r requirements.txt
```

Download dataset into `data/raw/food.parquet`:

```bash
curl -L -o data/raw/food.parquet "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet?download=true"
```

Run the complete audited pipeline sequentially from `c:\mlproject`:

1. `python run_stage1.py` — Inspect raw `food.parquet` and extract valid NOVA (1–4) rows.
2. `python run_stage2_eda.py` — Run EDA summary and generate `results/plots/01_*.png`–`07_*.png`.
3. `python run_stage3_preprocessing.py` — Strip HTML, quarantine contradictory clones, sanitize nutrition, and create 70/10/20 group-stratified splits.
4. `python run_stage4_features.py` — Verify and export `strict_packaging`, `packaging_plus_category`, and `extended_metadata` features.
5. `python run_stage5_to_7_benchmark.py` — Run fold-wise leak-free CV across all 10 models, imbalance comparison, regime comparison, calibration/ROC/PR plots, and 1.08M verification.
6. `python run_stage8_extra_analysis.py` — Run modality recovery, ablation, SHAP, error analysis, leak-free 2D PCA/t-SNE, and subgroup robustness.
7. `python run_stage9_report.py` — Generate `Final_Report.pdf`.
8. `python build_notebooks.py` — Regenerate `notebooks/01_*.ipynb`–`05_*.ipynb`.
9. `python -m pytest -v tests/test_pipeline.py` — Run all automated anti-leakage and pipeline integrity tests.
