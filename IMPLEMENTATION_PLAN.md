# IMPLEMENTATION PLAN — NOVA Food Classification Project Optimization

**Date:** 2026-11-30  
**Branch:** `improvement-audit-v2` (branched cleanly from `main` commit `6d23289`)  
**Objective:** Audit, strengthen, benchmark, verify, and document the NOVA 4-class food processing classification pipeline (`raw_text_packaging` primary honest benchmark + `strict_packaging`, `packaging_plus_category`, `extended_metadata`, and full `1.08M` verification) ahead of viva in 2 days.

---

## 1. Current Project Architecture
- **Data Extraction (`src/data_loader.py`):** DuckDB queries `data/raw/food.parquet` (`4,807,583` rows, `111` columns, `7.72 GB`, ODbL license, downloaded 2026-11-28) -> extracts `1,120,043` valid NOVA (1–4) rows into `data/processed/nova_valid_products.parquet`.
- **Preprocessing & Splitting (`src/preprocessing.py`):** Barcode deduplication (`1,120,022`), HTML stripping & text normalization, quarantine of `3,002` contradictory clones, removal of `39,771` consistent clones -> `1,077,249` clean rows (`937,604` groups). Drops 7 OFF oracle fields (`known_ingredients_n`, `unknown_ingredients_n`, `ingredients_from_palm_oil_n`, `with_sweeteners`, `with_non_nutritive_sweeteners`, `popularity_key`, `scans_n`). Performs 10-fold `StratifiedGroupKFold` (`seed=2026`) -> `754,073` train / `107,726` val / `215,450` test, plus group-preserving benchmark subsets (`70,000` / `10,000` / `20,000`).
- **Feature Engineering (`src/feature_engineering.py`):** `PackagingFeatureExtractor` with 4 provenance modes:
  - `raw_text_packaging` (278 dense float32 features): nutrition (26), raw-text additive E-numbers & synonyms (24), raw ingredient complexity/keywords + 200 word TF-IDF features (228).
  - `strict_packaging` (289 features): swaps raw additive regexes for OFF-parsed `additives_tags`.
  - `packaging_plus_category` (373 features): adds clean `categories_tags` and `countries_tags`.
  - `extended_metadata` (439 features): adds clean product name TF-IDF, brand frequency, language, and non-oracle labels.
- **Benchmarking (`src/models.py`):** All 10 compulsory models + Soft-Voting Ensemble on `raw_text_packaging`, validation-only selection (`validation_metrics.csv`), validation-fitted calibration, class-imbalance study, 4-way provenance comparison, and full `1.08M` LightGBM verification.
- **Improvements (`src/improvements.py`, `run_stage5b_fast.py`, `run_mlp_lgbm.py`):** Cleanlab 5-fold OOF noise filtering (removed `1,803` / `2.58%` train rows -> `68,197`), Optuna-tuned XGBoost + LightGBM stacking (`0.9037` test Macro F1), and PyTorch Residual MLP + LightGBM (`0.9028` test Macro F1).
- **Extra Analysis & Report (`src/extra_analysis.py`, `src/report_generator.py`, `tests/test_pipeline.py`):** Modality recovery ablations, SHAP explanations, error analysis, subgroup robustness, OOS PCA/LDA & test t-SNE, 11 pytest anti-leakage tests, `Final_Report.pdf`.

---

## 2. Dataset Characteristics
- **Total Clean Products:** `1,077,249` across `937,604` `split_group_id` groups.
- **Heavy Class Imbalance (Benchmark Test `20,000`):** NOVA 1 = `2,152` (10.76%), NOVA 2 = `1,141` (5.71%), NOVA 3 = `3,634` (18.17%), NOVA 4 = `13,073` (65.36%).
- **Multilingual & Noisy Crowdsourced Labels:** Top languages: English (`533,806` raw), French (`309,352`), German (`92,771`), Spanish (`57,299`), Italian (`30,155`); `48,879` clean rows contain non-Latin scripts (`ru`, `bg`, `el`, `ar`, `ja`, etc.).
- **Structural Missingness:** `ingredients_text` is missing on `4.74%` overall (`70.98%` of NOVA 2 items in raw valid set vs `0%` in NOVA 3/4!).

---

## 3. Existing Methods & Current Measured Performance
On **70k Benchmark (`raw_text_packaging`, 20k Test)**:
- Majority Baseline: Acc `0.6537`, Macro F1 `0.1976`, ROC-AUC `0.5000`
- AdaBoost: Acc `0.8958`, Macro F1 `0.8591`, ROC-AUC `0.9669`
- Decision Tree (Tuned): Acc `0.9052`, Macro F1 `0.8677`, ROC-AUC `0.9720`
- PCA (95% Var) + LogReg: Acc `0.9083`, Macro F1 `0.8694`, ROC-AUC `0.9806`
- LogReg (No PCA): Acc `0.9097`, Macro F1 `0.8716`, ROC-AUC `0.9818`
- Gradient Boosting (sklearn): Acc `0.9154`, Macro F1 `0.8810`, ROC-AUC `0.9839`
- CatBoost: Acc `0.9229`, Macro F1 `0.8928`, ROC-AUC `0.9860`
- Random Forest (Tuned): Acc `0.9237`, Macro F1 `0.8931`, ROC-AUC `0.9849`
- LightGBM: Acc `0.9292`, Macro F1 `0.8994`, ROC-AUC `0.9881`
- XGBoost: Acc `0.9312`, Macro F1 `0.9036`, ROC-AUC `0.9887`
- Soft-Voting Ensemble (val-selected): Acc `0.9307`, Macro F1 `0.9013`, ROC-AUC `0.9880`
- Stacked Ensemble (Cleanlab + Optuna XGB + LGBM): Acc `0.9323`, Macro F1 `0.9037`, ROC-AUC `0.9844`
- PyTorch MLP + LightGBM: Acc `0.9318`, Macro F1 `0.9028`, ROC-AUC `0.9857`

On **70k Regime Comparison (20k Test)**:
- `strict_packaging` (XGBoost): Acc `0.9422`, Macro F1 `0.9125`
- `packaging_plus_category` (XGBoost): Acc `0.9577`, Macro F1 `0.9476`
- `extended_metadata` (LightGBM): Acc `0.9592`, Macro F1 `0.9502`

On **Full 1.08M Scale (`754k` train / `215k` test, LightGBM)**:
- `raw_text_packaging`: Acc `0.9376`, Macro F1 `0.9188`, ROC-AUC `0.9916`
- `strict_packaging`: Acc `0.9502`, Macro F1 `0.9309`, ROC-AUC `0.9946`
- `extended_metadata`: Acc `0.9517`, Macro F1 `0.9349`, ROC-AUC `0.9850`

---

## 4. Missing Assignment Requirements & Gaps Identified
1. **Sparse High-Dim Word + Character TF-IDF & Hybrid Text+Structured Architecture (Phases 4–5):** Currently `raw_text_packaging` restricts ingredient text to **only 200 Latin-only word TF-IDF features**, discarding all E-numbers (`e322`), non-Latin scripts (`48,879` rows!), and character n-grams (`3–5`). No sparse text linear classifier (`20k–50k` word+char TF-IDF -> LogReg / Calibrated LinearSVC / SGD) or Hybrid Text + GBDT fusion exists yet!
2. **Preprocessing Audit Gaps (Phase 1):**
   - `build_ingredient_skeleton()` strips non-Latin chars (`7,998` rows become empty skeletons) and digits (`e322` -> `e`).
   - `salt_sodium_inconsistent_gt_1g` (`2,848` rows) and `macro_sum_gt_105g` (`3,566` rows) were unquantified.
   - `PackagingFeatureExtractor` only creates `_missing` flags for 5/8 nutrients, uses `.fillna(0.0)` in `fat_x_emulsifier`, and never compares **median imputation vs native NaN handling** on `val_bench`.
3. **Macro-F1 Post-Processing & Hierarchical Classification (Phase 6):** No validation-tuned **class probability multipliers** (`argmax(w[k] * p[k])`, especially critical since NOVA 3 F1 is `0.849` vs NOVA 4 `0.964`) and no **2-stage hierarchical classification** test (NOVA 4 vs 1–3, then 1 vs 2 vs 3).
4. **Evaluation & Extra Analysis Gaps (Phases 2 & 9):**
   - Missing **SCER** (`|true - pred| >= 2`), **ECE**, **Log Loss**, **Macro Precision/Recall**, **NOVA-4 FPR/FNR**, and **model size/memory** in centralized outputs.
   - Missing **simulated missingness robustness** (artificially dropping/corrupting modalities cleanly), **learning curves** (`10k -> 754k`), **paired group-block bootstrap CIs**, and **confidence-coverage abstention analysis**.
5. **Deliverables & Viva Suite (Phases 14–15):** Missing `PREPROCESSING_AUDIT.md`, `LEAKAGE_AUDIT.md`, `DATASET_STATISTICS.json`, `FEATURE_PROVENANCE.csv` (detailed), `EXPERIMENT_LOG.csv`, `FINAL_RESULTS.csv`, `PER_CLASS_RESULTS.csv`, `HYPERPARAMETERS.json`, `BEFORE_VS_AFTER.md`, `CHANGELOG.md`, `FINAL_VERIFICATION.md`, and the 5 viva prep files (`VIVA_GUIDE.md`, `VIVA_QUESTIONS.md`, `CHEATSHEET.md`, `PROJECT_FLOW.md`, `TWO_DAY_STUDY_PLAN.md`).

---

## 5. Potential Bugs & Leakage Checks
- **Historical Test Exposure (Disclosed):** `test_bench` (`20,000` rows) was already evaluated in Round 2 and Stage 5b; therefore it is a **previously inspected test set**, NOT an untouched lockbox. All new development decisions, tuning, blending, and class-weight adjustments will be driven **exclusively by `val_bench` / `val_full`** (and group-aware CV on `train`), with `test_bench` / `test_full` evaluated strictly once at freeze.
- **Regex Non-Latin Bug in Skeleton/TF-IDF:** `token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b"` drops E-numbers (`e322`, `e471`) and Cyrillic/Arabic/Greek/Asian words. Fixing this in Branch A (Unicode `\b\w{2,}\b` + `char_wb (3,5)`) recovers massive genuine packaging signal without any leakage!
- **Label Circularity Risk:** `strict_packaging` (`additives_tags`) and `packaging_plus_category` (`categories_tags`) rely partly on OFF's own parsers/taxonomy used in rule-based NOVA tagging. We retain `raw_text_packaging` as the strictest leak-free benchmark while reporting `strict_packaging`, `packaging_plus_category`, and `extended_metadata` transparently with explicit provenance boundaries.

---

## 6. Prioritized Experiment Roadmap
| Priority | Experiment / Workstream | Expected Impact | Runtime Est. (24-core CPU) |
|---|---|---|---|
| **P0** | Phase 1 Audits: missing-value comparison (median+flags vs native NaN) & conservative nutrition cleaning | Scientific rigor (+0.0–0.2% F1) | ~2 min |
| **P1** | **Branch A Sparse Text Classifier**: Word `(1,2)` (Unicode `\w+`, 50k) + Char_wb `(3,5)` (50k) TF-IDF -> tuned LogisticRegression vs Calibrated LinearSVC vs SGDClassifier vs ComplementNB | **+1.5% to +3.0% Macro F1** on `raw_text_packaging`! | ~3–5 min |
| **P2** | **Enhanced Branch B Structured Features**: first-3-ingredient cues, non-Latin script indicators, all nutrition missingness flags, TruncatedSVD(64) of sparse text + OOF Branch A probabilities -> LightGBM, XGBoost, CatBoost | **+1.0% to +2.0% Macro F1** | ~6–10 min |
| **P3** | **Hybrid Fusion (`P_text` + `P_structured`) & Multi-Model Blending/Stacking**: Validation-optimized soft voting + OOF LR stacking (Text + LGBM + XGB + CatBoost + MLP) | **+0.3% to +0.8% Macro F1** | ~5 min |
| **P4** | **Phase 6 Macro-F1 Optimization**: Class weighting vs constrained validation-tuned **class multipliers** (`argmax(w[k]*p[k])`) vs **2-stage Hierarchical Classifier** | **+0.3% to +1.0% Macro F1** | ~2 min |
| **P5** | **Full-Scale (`754k` train / `215k` test) Training** of winning Hybrid Text + LightGBM + Class-Adjustment pipeline across `raw_text_packaging` and `strict_packaging` + Learning Curves (`10k -> 754k`) | **+1.5% to +2.5% Macro F1** from 10.7× more data | ~12–18 min |
| **P6** | **Phase 9 Extra Analyses**: SCER, ECE, abstention curve, simulated missingness robustness, paired group-block bootstrap CIs | High rubric impact (6/20 marks) | ~5 min |
| **P7** | Automated Tests + Final Report PDF + Complete Viva Prep Suite | 100% submission readiness | ~5 min |

---

## 7. Viva Complexity & Fallback Strategies
- **Viva Understandability:** Every chosen model uses transparent building blocks (TF-IDF word/char n-grams + Logistic Regression, LightGBM/XGBoost/CatBoost trees, probability averaging, class threshold multipliers) that students can explain cleanly in 2 days with concrete numerical examples.
- **Fallbacks:** Keep all sparse text matrices in CSR `float32`; set `n_jobs=1` inside Windows multiprocessing-sensitive calls (or wrap with `if __name__ == "__main__":`); save per-stage checkpoints to `results/v2_experiments/` so nothing is lost on interruption.
