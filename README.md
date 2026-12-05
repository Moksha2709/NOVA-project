# How Processed Is This Food? — NOVA Group Prediction

Predict a packaged food's **NOVA processing group (1–4)** from the information on its package, and measure how much of
"ultra-processed" each kind of information recovers.

- **Dataset:** Open Food Facts product database (Hugging Face `openfoodfacts/product-database`, `food.parquet`),
  downloaded 2026-11-28, 7.72 GB, 4,807,583 products × 111 columns, **licence: ODbL** (database) / DbCL (contents).
  1,120,043 products carry a valid NOVA 1–4 label → 1,077,249 after cleaning.
- **Ranking metric:** macro-averaged F1 on the untouched test set (`test_bench`, 20,000 products, group-disjoint from training).
- **Selection rule:** every choice (features, hyperparameters, blend weights, final model) is made on the validation set
  (`val_bench`, 10,000); the test set is only reported.
- **Report:** [`Final_Report.pdf`](Final_Report.pdf) (LaTeX source: [`report/Final_Report.tex`](report/Final_Report.tex)) · **All results:** [`results/ALL_MODELS_RESULTS.csv`](results/ALL_MODELS_RESULTS.csv)

**Team**

| Name | Roll number |
|---|---|
| G V N Mokshagna | BT2024234 |
| Vivek | BT2024039 |
| Siddhartha Reddy | BT2024049 |
| Harsha | BT2024148 |
| Varshith | IMT2024044 |

## Headline results (test_bench, 20,000 products)

**Every model below is trained on the same 200,000-product sample** and scored on the same validation (10k) and test (20k) sets.

| | Train rows | Test macro F1 | Accuracy | Weighted F1 | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | 200k | 0.1976 | 0.6536 | 0.5167 | 0.5000 |
| Best required benchmark model (LightGBM, validation-selected) | 200k | 0.9152 | 0.9402 | 0.9403 | 0.9904 |
| Packaging-only hybrid (text-informed LightGBM) | 200k | 0.9415 | 0.9625 | 0.9623 | 0.9947 |
| **Final: text-informed LightGBM, + category, country, name, brand, labels, language** | **200k** | **0.9699** | **0.9748** | **0.9748** | **0.9978** |

Final model per class (test): NOVA 1 F1 0.962 · NOVA 2 0.993 · NOVA 3 0.940 · NOVA 4 0.985.
95% paired group-bootstrap CI of the final test macro F1: 0.9670–0.9730 (`results/final_bootstrap_ci.csv`).

**What moved the score (paired group bootstrap, B=1000, all at 200k):**
hybrid text + structured architecture vs best required model +0.0263 (CI +0.0219…+0.0309) ·
adding categories & countries +0.0263 (CI +0.0220…+0.0308) — both significant. (Training size, measured separately:
the same hybrid gains +0.0096 from 70k to 200k rows, CI +0.0057…+0.0133.) Putting all category tags into the text
model (S5, +0.0012) is not significant. Adding product name, brand, labels and language (S6) raised validation macro F1
from 0.9695 to 0.9703, so S6 became the final model; its test gain over S5 is **marginal** (+0.0010, CI −0.0001…+0.0021).
The final model is a single LightGBM, ~20× faster than the 5-model blend; the blend is better calibrated (ECE 0.0047 vs 0.0157)
and is the better tool for deciding when to abstain.

**Extra analysis on the final model** (`run_final_analysis.py`): SHAP shows the model rediscovered OFF's NOVA-4 markers
(emulsifiers/thickeners E322, E471, E412, E415, E440); removing categories collapses the category model (0.588) because
every product without categories is NOVA 4 in OFF's data; about 1-2% of near-identical products carry conflicting labels,
and in 24 of 40 inspected high-confidence errors the model fits the NOVA definition better than the label
(`results/label_noise_examples.csv`, with a reason for each).

Two headline numbers are reported on purpose: Open Food Facts derives NOVA 1/2 partly from categories, so
**0.9415 (packaging-only)** is the best estimate of what the printed package alone supports, and **0.9699 (final, with
category/country)** is the ranking number (categories/countries are allowed inputs in the problem statement). On test products
that have categories the category model still gains +0.028 over packaging-only, so the gain is not the "no categories" shortcut.

### Required benchmark (S1, 200k training rows, `raw_text_packaging` features)

All required models re-tuned on the 200k sample (3-fold group CV, feature extractor fitted inside each fold;
`run_required_200k.py`, results in `results/required_200k/`).

| Model | Val F1 | Test F1 | Accuracy | Weighted F1 | ROC-AUC | Train s | Infer s |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (val-selected) | 0.9198 | 0.9152 | 0.9402 | 0.9403 | 0.9904 | 51.0 | 1.010 |
| Soft-voting ensemble (XGB + LGBM + CatBoost + RF) | 0.9181 | 0.9123 | 0.9376 | 0.9380 | 0.9899 | 230.7 | 1.320 |
| XGBoost | 0.9164 | 0.9114 | 0.9355 | 0.9364 | 0.9902 | 106.9 | 0.159 |
| Random Forest (tuned) | 0.9107 | 0.8994 | 0.9287 | 0.9290 | 0.9870 | 22.0 | 0.127 |
| CatBoost | 0.8993 | 0.8980 | 0.9277 | 0.9279 | 0.9873 | 50.8 | 0.024 |
| Gradient Boosting (sklearn) | 0.8985 | 0.8919 | 0.9217 | 0.9220 | 0.9859 | 292.0 | 0.509 |
| Logistic Regression (no PCA) | 0.8906 | 0.8770 | 0.9134 | 0.9143 | 0.9830 | 7.5 | 0.026 |
| Decision Tree (tuned: depth 16, ccp_alpha 5e-5) | 0.8900 | 0.8768 | 0.9107 | 0.9115 | 0.9772 | 8.0 | 0.009 |
| PCA (95% variance) + Logistic Regression | 0.8894 | 0.8731 | 0.9106 | 0.9114 | 0.9816 | 9.7 | 0.040 |
| AdaBoost | 0.8745 | 0.8630 | 0.8990 | 0.8998 | 0.9684 | 215.1 | 0.670 |
| Majority baseline | 0.1976 | 0.1976 | 0.6536 | 0.5167 | 0.5000 | 0.0 | 0.000 |

Per-class precision/recall/F1/ROC-AUC, balanced accuracy, MCC, QWK, Brier, ECE and the severe-error rate for **every**
model (60 rows: stages S1, S3–S6 at 200k, plus the 70k scale reference R1/R2) are in `results/ALL_MODELS_RESULTS.csv` (readable copy: `results/ALL_MODELS_RESULTS.md`).
Confusion matrices (counts) for every model: `results/required_200k/confusion_matrices/` (S1), `results/v2_200k*/confusion_matrices/`
(S3–S6), `results/confusion_matrices/` and `results/v2_experiments/confusion_matrices/` (70k reference); all in one figure: `results/plots/23_all_confusion_matrices.png`.

### Stages

| Stage | Training rows | Features | Script | Results folder |
|---|---:|---|---|---|
| S1 required benchmark | 200,000 | raw_text_packaging (278 structured features) | `run_required_200k.py` | `results/required_200k/` |
| S3 hybrid | 200,000 | TF-IDF text model + structured + out-of-fold stacking | `run_v2_200k.py` | `results/v2_200k/` |
| S4 hybrid | 200,000 | S3 + categories, countries, OFF additive tags | `run_v2_200k.py --feature-mode packaging_plus_category` | `results/v2_200k_packaging_plus_category/` |
| S5 hybrid | 200,000 | S4 + all category/country tags in the text model | `run_v2_200k.py --feature-mode packaging_plus_category --text-tags` | `results/v2_200k_packaging_plus_category_texttags/` |
| **S6 hybrid (final)** | 200,000 | S5 + product name, brand frequency, labels, language | `run_v2_200k.py --feature-mode extended_metadata --text-tags --reuse-text-ckpt ...` | `results/v2_200k_extended_metadata_texttags/` |
| R1 (70k reference) | 70,000 | as S1 | `run_stage5_to_7_benchmark.py` | `results/` |
| R2 (70k reference) | 70,000 | as S3 (development run, formerly "S2") | `run_v2_experiments.py` | `results/v2_experiments/` |

The 70k runs are kept only to measure the effect of training size (every required model and the hybrid improve with 200k rows).

## Demo app (live prediction)

```bash
python train_demo_model.py     # once, ~5 min: trains + saves the final S6 LightGBM to results/demo_model/
python make_demo_examples.py   # once: picks real test-set products as one-click examples
streamlit run app.py           # opens http://localhost:8501
```

Enter a product's name, brand, ingredient list, categories, countries, labels, language and (optionally) nutrition, or load a real test-set
example. The app shows the predicted NOVA group, the probability of each group, the ingredient-text model's own opinion,
and the 10 factors that drove this prediction (per-product SHAP values). A **Batch** tab predicts a whole CSV.

The app uses the final model (S6 text-informed LightGBM, test macro F1 0.9699). `train_demo_model.py` verifies the saved
model through the app's own input path: on the 20,000 test products it gives macro F1 0.9699 and 100% identical predictions
to the evaluated model (`tests/test_predict.py` re-checks this).
Limitations: additives are inferred only from explicit E-numbers in the ingredient text (OFF also recognises additive names);
without categories the model leans to NOVA 4 (the app shows a warning).

## Environment

- Python **3.14** (tested on 3.14.4, Windows 11, CPU only; i7-14650HX, 16 GB+ RAM recommended for the 200k runs).
- `pip install -r requirements.txt`
- A LaTeX installation with `pdflatex` and `latexmk` (TinyTeX, TeX Live or MiKTeX) to build the report.
- Tested versions: numpy 2.4.4, pandas 3.0.6, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10,
  torch 2.13.0 (CPU), shap 0.54.1, cleanlab 2.9.0, optuna 5.1.0.
- Seed: 2026 everywhere.

## Run order

Place the downloaded `food.parquet` in `data/raw/`. Run all commands from the repository root.

```bash
# 1. Data
python run_stage1.py                  # inspect raw OFF parquet, keep valid NOVA 1-4 rows
python run_stage2_eda.py              # EDA tables + figures 01-07
python run_stage3_preprocessing.py    # cleaning, dedup, grouped 70/10/20 split, benchmark samples
python run_stage4_features.py         # feature regimes (raw_text / strict / +category / extended)

# 2. Development stage at 70k (R1, R2): needed - run_v2_experiments.py chooses the text model and settings the 200k hybrid reuses
python run_stage5_to_7_benchmark.py   # required benchmark at 70k (R1)
python run_stage8_extra_analysis.py   # 70k extra analyses
python run_v2_experiments.py          # hybrid at 70k (R2); selects text model, missing-value strategy (val only)
python run_v2_extra_analyses.py       # 70k abstention / missingness / bootstrap

# 3. Required benchmark at 200k (S1): DT, RF, PCA+LR vs LR, AdaBoost, GB, XGBoost, LightGBM, CatBoost, baseline
python run_required_200k.py           # ~80 min: tuning (3-fold group CV), metrics, CMs, information sources, 2D projections

# 4. Hybrid models (200k)
python run_v2_200k.py                                                     # S3  (~20 min)
python run_v2_200k.py --feature-mode packaging_plus_category \
       --reuse-text-ckpt results/v2_200k/ckpt_text_branch.npz             # S4  (~5 min)
python run_v2_200k.py --feature-mode packaging_plus_category --text-tags  # S5  (~20 min)
python run_v2_200k.py --feature-mode extended_metadata --text-tags \
       --reuse-text-ckpt results/v2_200k_packaging_plus_category_texttags/ckpt_text_branch.npz   # S6 (~5 min, FINAL)

# 5. Consolidation, statistics, figures, report
python build_all_results.py           # results/ALL_MODELS_RESULTS.csv / .md
python run_final_bootstrap.py         # results/final_bootstrap_ci.csv
python run_final_robustness.py        # results/final_robustness_subgroups.csv
python run_final_analysis.py          # final-model SHAP, stress test, calibration/abstention, label noise (plots 25-29)
python make_final_plots.py            # figures 22-24
python run_stage9_report.py           # LaTeX report: report/Final_Report.tex -> Final_Report.pdf (needs pdflatex)
python build_notebooks.py             # notebooks/ (results walkthroughs, executed)

# 6. Tests (leakage, split disjointness, metric correctness, result completeness)
python -m pytest tests/
```

Every script in the repository is part of this run order (earlier exploratory scripts were removed; they remain in the
git history).

## Repository layout

```text
data/raw/food.parquet           original OFF download (not in git)
data/processed/                 cleaned data, grouped splits (train/val/test _full and _bench), feature summaries
src/data_loader.py              DuckDB loading + NOVA filtering
src/eda.py                      exploratory analysis
src/preprocessing.py            cleaning, deduplication, grouping, StratifiedGroupKFold split, group sampling
src/feature_engineering.py      packaging feature extractor (all regimes), leakage-safe
src/hybrid_pipeline.py          TF-IDF text builder, enhanced structured extractor, class-multiplier utilities
src/models.py                   required benchmark: tuning, PCA analysis, evaluation
src/evaluation.py               all metrics (incl. ECE, severe-error rate SCER)
src/extra_analysis.py           ablation, SHAP, 2D projections, robustness
make_latex_report.py            writes report/Final_Report.tex from saved results and compiles it
report/                         LaTeX source (Final_Report.tex) and compiled PDF
results/                        metrics, confusion matrices, plots, bootstrap CIs, robustness tables
tests/                          27 pytest tests (leakage, splits, metrics, result completeness)
```

## Leakage safeguards

- Group-disjoint splits (recipe hash / name+brand), verified by tests: 0 shared barcodes or groups between train, validation
  and test, including the 200k training sample.
- OFF-derived fields (nova_*, nutriscore_*, ecoscore_*, parser counts, sweetener flags) are removed before feature extraction.
- All vectorisers, imputers, SVD and PCA are fitted on training rows only; stacked text probabilities for training rows are
  5-fold group out of fold predictions.
  
