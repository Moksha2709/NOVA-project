# How Processed Is This Food? — NOVA Group Prediction

Multi-class machine learning system to predict the **NOVA food processing group (1–4)** of packaged food products from packaging information (ingredients, additives, nutrition facts, categories, countries, and product metadata), using the Open Food Facts database.

## Project Status

| Stage | Description | Status | Notes |
| ----- | ----------- | ------ | ----- |
| Stage 1 | Dataset Collection & Inspection | Completed | Downloaded `food.parquet` (7.18 GiB, 4,807,583 rows); extracted 1,120,043 valid NOVA (1–4) rows into `data/processed/nova_valid_products.parquet` (257.64 MB) |
| Stage 2 | Exploratory Data Analysis (EDA) | Completed | Analyzed class imbalance, multilingual distribution, missingness by NOVA, outliers, correlations, and label reliability; generated 7 EDA plots |
| Stage 3 | Data Cleaning & Preprocessing | Completed | Removed 21 duplicate barcodes and 41,038 exact clones (`1,078,984` clean rows); sanitized nutrition outliers; created leakage-safe 80/20 `StratifiedGroupKFold` split (`863,187` train / `215,797` test, `0` shared groups) + `80k`/`20k` benchmark split |
| Stage 4 | Feature Engineering | Completed | Built `356` fit-on-train packaging features across 5 modalities (`nutrition`: 25, `additives`: 38, `ingredients`: 141, `categories`: 64, `metadata`: 88) |
| Stage 5 | Train/Test Split & Majority Baseline | Completed | Majority Baseline evaluated (`Accuracy = 0.6528`, `Macro F1 = 0.1975`) |
| Stage 6 | Model Benchmarking | Completed | Tuned and benchmarked all 10 required models + full-scale `1.08M`-row `LightGBM` verification |
| Stage 7 | Evaluation & Model Comparison | Completed | Saved `results/metrics.csv`, `results/metrics_with_full_scale.csv`, confusion matrices, and benchmark plots |
| Stage 8 | Extra Analysis & Visualization | Completed | Ran 14 information-recovery & ablation experiments (`E1–E9` + leave-one-group-out), SHAP per-class & NOVA-4 interpretability, error analysis (`4.12%` error rate), and 2D PCA/t-SNE separation |
| Stage 9 | Final Report & Deliverables | Completed | Generated `Final_Report.pdf`, 5 modular notebooks in `notebooks/`, `results/`, and final `README.md` |

### Stage 8 Key Findings (Information Recovery, Ablation & Interpretability)

- **Information Recovery (Macro F1 / NOVA 4 F1):**
  - `E1: Nutrition Only` = `0.6430` / `0.8121`
  - `E2: Categories Only` = `0.6996` / `0.7518`
  - `E3: Ingredients Only` = `0.8470` / `0.9511`
  - `E4: Additives Only` = `0.5976` / `0.8677`
  - `E5: Metadata Only` = `0.4781` / `0.7243`
  - `E6: Ingredients + Additives` = `0.8665` / `0.9696`
  - `E7: Ingredients + Additives + Categories` = `0.9450` / `0.9734`
  - `E8: Nutrition + Categories (No Text)` = `0.8081` / `0.8760`
  - `E9: All Features` = `0.9518` / `0.9751`
- **Leave-One-Group-Out Ablation (vs `0.9518` full Macro F1):** Dropping **Ingredients** causes the largest drop (`0.8879`, `-0.0639`), followed by **Categories** (`0.9184`, `-0.0334`), **Additives** (`0.9372`, `-0.0146`), and **Nutrition** (`0.9486`, `-0.0032`), while **Metadata** is redundant (`0.9520`).
- **Top SHAP Drivers:** `ingredients_n`, `ingredient_text_len`, `additives_tag_count`, `has_thickener_stabilizer_additive`, `kw_flavouring`, `ingredient_comma_count`, `cat__en_fats`, and `kw_salt`.
- **Error Analysis:** `824` errors on `20,000` test rows (`4.12%`); `65.8%` of errors lie on the **NOVA 3 vs NOVA 4** boundary (`347` true 4 -> pred 3; `195` true 3 -> pred 4), reflecting crowd-sourced label noise and ultra-processed formulations lacking E-number tags.

### Stage 5–7 Benchmark Results (20,000-Product Test Set, Ranked by Macro F1)

| Model | Accuracy | Macro F1 | Weighted F1 | OVR ROC-AUC | Train (s) | Infer (s) |
| ----- | -------- | -------- | ----------- | ----------- | --------- | --------- |
| **LightGBM (Full 1.08M Split)** | **0.9648** | **0.9608** | **0.9652** | **0.9973** | 73.71 | 8.133 |
| **LightGBM** | **0.9588** | **0.9518** | **0.9591** | **0.9959** | 29.88 | 0.758 |
| XGBoost | 0.9578 | 0.9500 | 0.9580 | 0.9958 | 32.39 | 0.109 |
| CatBoost | 0.9532 | 0.9435 | 0.9533 | 0.9945 | 144.90 | 0.028 |
| Random Forest (Tuned) | 0.9458 | 0.9354 | 0.9462 | 0.9934 | 10.87 | 0.220 |
| Gradient Boosting (sklearn) | 0.9460 | 0.9346 | 0.9461 | 0.9928 | 98.66 | 0.469 |
| Logistic Regression (No PCA) | 0.9292 | 0.9166 | 0.9311 | 0.9913 | 4.21 | 0.028 |
| Decision Tree (Tuned) | 0.9307 | 0.9138 | 0.9314 | 0.9822 | 3.48 | 0.007 |
| PCA (95% Var, 236 PCs) + Logistic Regression | 0.9200 | 0.9035 | 0.9223 | 0.9897 | 6.01 | 0.049 |
| AdaBoost | 0.9133 | 0.8928 | 0.9129 | 0.9725 | 88.37 | 0.926 |
| Majority Baseline | 0.6528 | 0.1975 | 0.5157 | 0.5000 | 0.02 | 0.000 |

### Key Stage 1 & Stage 2 Findings
- **Raw dataset (`food.parquet`):** `4,807,583` products across `116` columns; `1,120,043` (`23.3%`) carry valid NOVA labels (`1–4`), spanning `1,120,022` unique barcodes.
- **Class imbalance:** NOVA 1 = `133,115` (`11.88%`), NOVA 2 = `65,515` (`5.85%`), NOVA 3 = `204,477` (`18.26%`), NOVA 4 = `716,936` (`64.01%`).
- **Informative missingness:** `ingredients_text` is missing for `70.98%` of NOVA 2 products vs `4.91%` of NOVA 1 and `0.00%` of NOVA 3/4; `categories_tags` is missing for `17.00%` of NOVA 4 vs `0.00%` of NOVA 1–3.
- **Multilingual & duplicate structure:** Top languages are `en` (`533,806`), `fr` (`309,352`), `de` (`92,771`), `es` (`57,299`). `140,257` records share duplicate non-empty `ingredients_text` and `41,539` share `(product_name, ingredients_text)`, motivating group-aware splitting.
- **Label noise & rule-derived signals:** `7,756` NOVA 1 products have `additives_n > 0`, while `96,241` NOVA 4 products have `additives_n == 0` (ultra-processed via industrial ingredients without E-numbers).

## Dataset Source & Citation

- **Source:** Open Food Facts Product Database on Hugging Face (`openfoodfacts/product-database`, `food.parquet`)
- **URL:** `https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet?download=true`
- **Download Date:** 2026-11-28
- **License:** Open Database License (ODbL) — Open Food Facts contributors

## Project Structure

```text
c:\mlproject\
├── data/
│   ├── raw/                  # Original downloaded food.parquet
│   └── processed/            # Cleaned, split, and feature-engineered artifacts
├── notebooks/                # Stagewise exploration and analysis notebooks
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
├── results/
│   ├── metrics.csv
│   ├── metrics_with_full_scale.csv
│   ├── ablation_results.csv
│   ├── confusion_matrices/
│   ├── plots/
│   └── best_model/
├── README.md
├── requirements.txt
└── Final_Report.pdf
```

## Environment & Run Order

Python 3.14+ (`C:\Users\moksh\AppData\Local\Python\bin\python.exe`). Install dependencies with:

```bash
pip install -r requirements.txt
```

Run the full pipeline sequentially from `c:\mlproject`:

1. `python run_stage1.py` — Inspect raw `data/raw/food.parquet` and extract valid NOVA (1–4) products.
2. `python run_stage2_eda.py` — Run EDA summary and generate `results/plots/01_*.png` through `07_*.png`.
3. `python run_stage3_preprocessing.py` — Deduplicate, sanitize nutrition outliers, and create leakage-safe `StratifiedGroupKFold` splits.
4. `python run_stage4_features.py` — Fit packaging feature extractor on train split and generate `356` features across 5 modalities.
5. `python run_stage5_to_7_benchmark.py` — Train/tune Majority Baseline, Decision Tree, Random Forest, PCA vs No-PCA Logistic Regression, AdaBoost, Gradient Boosting (sklearn), XGBoost, LightGBM, CatBoost, and full-scale 1.08M verification.
6. `python run_stage8_extra_analysis.py` — Run E1–E9 modality recovery, leave-one-group-out ablation, SHAP, error analysis, and 2D PCA/t-SNE projections.
7. `python run_stage9_report.py` — Generate `Final_Report.pdf`.
8. `python build_notebooks.py` — Regenerate the 5 modular notebooks in `notebooks/`.
