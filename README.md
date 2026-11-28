# How Processed Is This Food? — NOVA Group Prediction (Audited)

Multi-class machine learning system to predict the **NOVA food processing group (1–4)** of packaged food products from packaging information using the Open Food Facts database. Following a full scientific audit ([AUDIT_REPORT.md](AUDIT_REPORT.md)), the pipeline separates **Strict Packaging-Only** features (`195` features: nutrition, HTML-cleaned raw ingredients, additive signals) from **Extended Metadata** (`345` features), uses **fold-wise `StratifiedGroupKFold` cross-validation**, and enforces a **70/10/20** group-aware split.

## Project Status

| Stage / Phase | Description | Status | Notes |
| ----- | ----------- | ------ | ----- |
| Stage 1 | Dataset Collection & Inspection | Completed | Downloaded `food.parquet` (7.18 GiB, `4,807,583` rows, `111` columns); extracted `1,120,043` valid NOVA (1–4) rows |
| Stage 2 | Exploratory Data Analysis (EDA) | Completed | Analyzed class imbalance, multilingual distribution, missingness by NOVA, outliers, correlations, and label reliability |
| Stage 3 (Audited) | Cleaning, Deduplication & 70/10/20 Split | Completed | Stripped HTML markup; quarantined `3,002` contradictory clone rows; removed `39,771` consistent clones (`1,077,249` clean rows); dropped 7 DB parser-oracle fields; `754,073` train / `107,725` val / `215,451` test (`0` shared barcodes/groups) |
| Stage 4 (Audited) | Leakage-Free Packaging Feature Engineering | Completed | Sklearn-compatible `PackagingFeatureExtractor` with `strict_packaging` (`195`), `packaging_plus_category` (`279`), and `extended_metadata` (`345`) |
| Stages 5–7 (Audited) | Fold-Wise CV Benchmarking & Calibration | Completed | Benchmarked all 10 mandatory models with fold-wise CV, imbalance study (`val`), ROC/PR & calibration curves, and full-scale `1.08M` verification |
| Stage 8 (Audited) | Extra Analysis, SHAP & Robustness | Completed | `16` modality/ablation runs, SHAP on `strict_packaging`, error analysis, train-fitted 2D PCA/t-SNE, and language/country/unseen-brand robustness |
| Stage 9 (Audited) | Final Report, Tests & Deliverables | Completed | Generated [Final_Report.pdf](Final_Report.pdf), [AUDIT_REPORT.md](AUDIT_REPORT.md), `9/9` passing `pytest` checks, notebooks, and final `README.md` |

## Pre-Audit vs. Audited Results Comparison

| Pipeline Version | Model | Accuracy | Macro F1 | Key Methodological Difference |
| --- | --- | --- | --- | --- |
| Pre-Audit Original (356 feats, 80/20) | LightGBM | 0.9588 | 0.9518 | Included HTML `<span>` tags, OFF parser flags, `en:nutriscore`, brands/names, pre-CV extractor fitting |
| Pre-Audit Original (Full 1.08M) | LightGBM | 0.9648 | 0.9608 | Pre-audit leaked feature extractor on 863k/215k |
| **Corrected Strict Packaging (195 feats, 70/10/20)** | **LightGBM** | **0.9384** | **0.9113** | Fold-wise CV, HTML stripped, zero DB/brand/category/name shortcuts |
| Corrected Packaging+Category (279 feats, 70/10/20) | LightGBM | 0.9544 | 0.9463 | Strict packaging + clean categories & countries (no brand/name shortcuts) |
| Corrected Extended Metadata (345 feats, 70/10/20) | LightGBM | 0.9539 | 0.9456 | Clean extended metadata (zero HTML/DB/`nutriscore` leakage) |
| **Corrected Full 1.08M Strict Packaging** | **LightGBM** | **0.9490** | **0.9234** | Full `754,073` train / `215,451` test (`strict_packaging`) |
| Corrected Full 1.08M Extended Metadata | LightGBM | 0.9652 | 0.9596 | Full `754,073` train / `215,451` test (clean `extended_metadata`) |

## Audited Benchmark Results (`strict_packaging`, 19,999 Test Products)

| Model | Accuracy | Macro F1 | Weighted F1 | OVR ROC-AUC | Brier | Train (s) | Infer (s) |
| ----- | -------- | -------- | ----------- | ----------- | ----- | --------- | --------- |
| **LightGBM (Full 1.08M, strict_packaging)** | **0.9490** | **0.9234** | **0.9490** | **0.9930** | **0.0789** | 29.18 | 6.819 |
| **LightGBM** | **0.9384** | **0.9113** | **0.9386** | **0.9908** | **0.0946** | 14.86 | 0.604 |
| XGBoost | 0.9381 | 0.9113 | 0.9383 | 0.9911 | 0.0930 | 31.03 | 0.112 |
| Random Forest (Tuned) | 0.9333 | 0.9058 | 0.9340 | 0.9883 | 0.1038 | 5.95 | 0.181 |
| CatBoost | 0.9327 | 0.9041 | 0.9328 | 0.9891 | 0.1023 | 119.71 | 0.029 |
| Gradient Boosting (sklearn) | 0.9269 | 0.8952 | 0.9270 | 0.9876 | 0.1090 | 87.68 | 0.502 |
| Decision Tree (Tuned) | 0.9204 | 0.8862 | 0.9211 | 0.9787 | 0.1242 | 1.72 | 0.005 |
| Logistic Regression (No PCA) | 0.9226 | 0.8859 | 0.9232 | 0.9859 | 0.1180 | 1.72 | 0.016 |
| PCA (95% Var, 134 PCs) + Logistic Regression | 0.9206 | 0.8847 | 0.9212 | 0.9848 | 0.1221 | 2.59 | 0.025 |
| AdaBoost | 0.9026 | 0.8663 | 0.9024 | 0.9731 | 0.6936 | 52.02 | 0.404 |
| Majority Baseline | 0.6536 | 0.1976 | 0.5167 | 0.5000 | 0.6927 | 0.00 | 0.000 |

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
