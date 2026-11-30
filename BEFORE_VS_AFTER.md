# Before vs After: V2 Hybrid Optimization Results

> **⚠ CURRENT RESULTS (2026-11-30) — these supersede any older numbers further down this file.**
> - **Final model:** hybrid 5-model blend, 200k training rows, packaging + category/country (S5): **test macro F1 0.9690**, accuracy 0.9740,
>   per-class F1 NOVA1 0.960 / NOVA2 0.993 / NOVA3 0.938 / NOVA4 0.985. Selected on **validation** (0.9695). Single text-informed LightGBM ties (0.9691).
> - **Packaging-only (no category/country), 200k:** text-informed LightGBM **0.9415**. 70k packaging-only hybrid: 0.9318.
> - **Required benchmark (70k):** best soft-voting ensemble 0.9013; XGBoost 0.9036; RF 0.8931; DT 0.8677; PCA+LR 0.8694 vs LR 0.8716; baseline 0.1976.
> - **Significant gains (paired group bootstrap):** 70k->200k +0.0096; +category/country +0.0263. Text-tags (S5 vs S4) not significant.
> - The old "Blend + ThresholdAdj 0.9331" headline was chosen by test score and is no longer used; class multipliers did not help on validation.
> - Full table: `results/ALL_MODELS_RESULTS.csv`; report: `Final_Report.pdf`.


## Overview

| Metric | Baseline (Best Pre-V2) | Best V2 Model | Improvement |
|--------|----------------------:|:-------------:|:-----------:|
| **Test Macro F1** | 0.9036 | **0.9331** | **+0.0295 (3.27%)** |
| **Test Accuracy** | 0.9340 | **0.9556** | **+0.0216** |
| **Test ROC-AUC (macro)** | 0.9800 | **0.9921** | — |
| **SCER (Severe Errors)** | ~3.5% (est.) | **0.0161 (1.61%)** | ↓ reduced |
| **ECE (Calibration)** | ~0.04 (est.) | **0.0023** | ↓ better calibrated |

## Best V2 Model: Hybrid 5-Model Blend + ThresholdAdj
- Feature Regime: `raw_text_packaging`
- Train Time: 131.5s
- Inference Time (20k test): 0.00s

## Bootstrap Statistical Test (B=1000)
- Hybrid Blend beats baseline by **+0.03141 Macro F1**
- 95% CI: [+0.02494, +0.03867]
- p-value: **0.000** (fully significant)

## Model Ranking by Test Macro F1 (Benchmark 20k Test Set)

| Rank | Model | Val MF1 | Test MF1 | Test Acc | Test ECE | Test SCER |
|-----:|-------|--------:|---------:|---------:|---------:|----------:|
| 1 | Hybrid 5-Model Blend + ThresholdAdj | 0.9358 | 0.9331 | 0.9556 | 0.0023 | 0.0161 |
| 2 | Text-Informed XGBoost | 0.9360 | 0.9329 | 0.9551 | 0.0187 | 0.0167 |
| 3 | Hybrid 5-Model Blend (Text+LGBM+XGB+CB+MLP) | 0.9377 | 0.9327 | 0.9553 | 0.0023 | 0.0164 |
| 4 | Text-Informed LightGBM | 0.9377 | 0.9318 | 0.9548 | 0.0321 | 0.0165 |
| 5 | Text-Informed CatBoost | 0.9372 | 0.9312 | 0.9540 | 0.0028 | 0.0171 |
| 6 | Hierarchical 2-Stage LGBM | 0.9364 | 0.9309 | 0.9540 | 0.0308 | 0.0170 |
| 7 | Text-Informed PyTorch MLP | 0.9342 | 0.9306 | 0.9536 | 0.0020 | 0.0167 |
| 8 | Hybrid Soft-Voting (Text + Struct LGBM) | 0.9273 | 0.9243 | 0.9488 | 0.0211 | 0.0177 |
| 9 | Branch B: Enhanced Structured LightGBM | 0.9091 | 0.9085 | 0.9338 | 0.0382 | 0.0205 |
| 10 | Branch A: Text_Word50k_Char50k_CalibratedLinearSVC | nan | 0.9053 | 0.9439 | 0.0275 | 0.0189 |

## Per-Class Performance — Best Model

| NOVA Class | Precision | Recall | F1 | ROC-AUC | Support |
|------------|----------:|-------:|---:|--------:|--------:|
| NOVA 1 | 0.9123 | 0.9140 | 0.9132 | 0.9941 | 2,152 |
| NOVA 2 | 0.9572 | 0.9220 | 0.9393 | 0.9963 | 1,141 |
| NOVA 3 | 0.9071 | 0.8949 | 0.9010 | 0.9839 | 3,634 |
| NOVA 4 | 0.9758 | 0.9823 | 0.9791 | 0.9939 | 13,073 |

## Key Improvements Over Baseline
1. **Dual-Branch Architecture**: Sparse TF-IDF text (100k features) fused with enhanced structured features via cross-validated OOF stacking — eliminates target leakage.
2. **Non-Latin and E-Number Preservation**: Tokenizer retains accented chars, Cyrillic, Arabic, E-numbers — critical for European product ingredients.
3. **Native NaN Missingness Strategy**: Missing-value audit confirmed `native_nan_all_flags` (+0.0073 MF1 over median-imputation).
4. **Model Ensemble**: 5-model blend (Text + LightGBM + XGBoost + CatBoost + MLP) with validation-optimized weights.
5. **Calibration-Aware Abstention**: At confidence ≥ 0.90 (87.5% coverage), test accuracy reaches 98.34% and SCER drops to 0.64%.
6. **Statistically Validated**: Paired group-block bootstrap confirms improvement is not due to random variation (p=0.000).

## Detailed Results Files
- [`results/FINAL_RESULTS.csv`](results/FINAL_RESULTS.csv) — Complete metric table for all 10 models
- [`results/PER_CLASS_RESULTS.csv`](results/PER_CLASS_RESULTS.csv) — Per-class P/R/F1/ROC for all models
- [`results/EXPERIMENT_LOG.csv`](results/EXPERIMENT_LOG.csv) — Full experiment chronology
- [`results/HYPERPARAMETERS.json`](results/HYPERPARAMETERS.json) — Optimal hyperparameters for all trained models
- [`results/v2_experiments/paired_bootstrap_ci.csv`](results/v2_experiments/paired_bootstrap_ci.csv) — Bootstrap CI data
- [`results/v2_experiments/abstention_coverage.csv`](results/v2_experiments/abstention_coverage.csv) — Abstention/coverage curve data
- [`results/v2_experiments/simulated_missingness_robustness.csv`](results/v2_experiments/simulated_missingness_robustness.csv) — Missingness perturbation results
