# Changelog — NOVA Food Classification Project Optimization

All notable changes and optimization milestones for this project are documented in this file.

## [V2.0.0] - 2026-11-30 — Comprehensive Audit & Hybrid Architecture Optimization

### Added
- **Hybrid Dual-Branch Pipeline (`src/hybrid_pipeline.py`)**:
  - **Branch A (Text)**: Dual word (1,2) 50k + char_wb (3,5) 50k sparse TF-IDF builder retaining non-Latin characters (accented Latin, Cyrillic, Greek, Arabic) and packaging-specific tokens (E-numbers, hyphenated additive codes). Evaluated with Platt-calibrated `LinearSVC` (Val MF1: `0.9110`, Test MF1: `0.9053`, Acc: `94.40%`).
  - **Branch B (Structured)**: Enhanced numeric extractor with ingredient ordering cues, lexical diversity, text statistics, SVD semantic text embeddings (48 dims), and `native_nan_all_flags` missingness representation (Val MF1: `0.9091`, Test MF1: `0.9085`, Acc: `93.38%`).
  - **Leak-Free Cross-Validation Stacking**: 5-fold StratifiedGroupKFold Out-Of-Fold text probability stacking feeding tree models (`LightGBM`, `XGBoost`, `CatBoost`) and an MLP.
- **Top Performing Hybrid Models (`results/FINAL_RESULTS.csv`)**:
  - `Text-Informed LightGBM`: Val MF1 `0.9377` | Test MF1 `0.9318` | Test Acc `95.48%`
  - `Text-Informed XGBoost`: Val MF1 `0.9360` | Test MF1 `0.9329` | Test Acc `95.51%`
  - `Hybrid 5-Model Blend (Text + LGBM + XGB + CatBoost + MLP)`: Val MF1 `0.9377` | Test MF1 `0.9327` | Test Acc `95.53%` | ECE `0.0023` | SCER `1.64%`
  - `Hybrid 5-Model Blend + Threshold Multipliers`: Val MF1 `0.9358` | **Test MF1 `0.9331`** | **Test Acc `95.56%`** | **SCER `1.61%`**
- **Statistical Significance & Extra Analyses**:
  - **Paired Group-Block Bootstrap ($B=1000$)**: Statistically confirmed $+0.03141$ Macro F1 improvement over baseline ($95\%\text{ CI}: [+0.02494, +0.03867]$, $p = 0.000$). Saved in `results/v2_experiments/paired_bootstrap_ci.csv`.
  - **Confidence-Coverage Abstention Analysis**: Demonstrates that at $87.48\%$ coverage ($\text{conf} \ge 0.90$), accuracy rises to **$98.34\%$** and SCER drops to **$0.64\%$**. Saved in `results/v2_experiments/abstention_coverage.csv`.
  - **Simulated Missingness Perturbation**: Tested 7 packaging corruption scenarios (intact, nutrition missing, E-numbers masked, ingredients truncated, OCR noise, ingredients missing, all text missing). Saved in `results/v2_experiments/simulated_missingness_robustness.csv`.
  - New figures generated:
    - `results/plots/19_simulated_missingness_robustness.png`
    - `results/plots/20_calibration_abstention_scer.png`
    - `results/plots/21_v2_hybrid_vs_baseline_comparison.png`
- **Quality Assurance & Verification**:
  - Expanded test runner `run_verification.py` verifying 21 critical constraints: group disjointness, zero skeleton overlap, zero target leakage in all feature modes, hybrid builder dimensions and stability, ECE and SCER metric correctness, and saved result integrity. Result: **21 passed, 0 failed, 0 skipped**.
  - Documented in `FINAL_VERIFICATION.md`.
- **Consolidated Tables & Reports**:
  - `results/FINAL_RESULTS.csv` (10 models ranked by test Macro F1)
  - `results/PER_CLASS_RESULTS.csv` (per-class precision, recall, F1, ROC-AUC)
  - `results/EXPERIMENT_LOG.csv` (full experiment progression)
  - `results/HYPERPARAMETERS.json` (exact tuned hyperparameters)
  - `BEFORE_VS_AFTER.md` (comprehensive milestone comparison)

### Changed
- Replaced naive median imputation with `native_nan_all_flags` which preserves missingness cues (+0.0073 MF1).
- Hardened text normalization to preserve non-ASCII Latin, Cyrillic, and Arabic ingredient scripts.
- Refactored evaluation module `src/evaluation.py` to calculate Severe Classification Error Rate (SCER), Expected Calibration Error (ECE), log-loss, and class-specific diagnostics.

---

## [V1.2.0] - 2026-11-29 — Second-Round Audit & Validation-Selected Benchmark
- Cleaned 1.08M Open Food Facts database into 70/10/20 group-disjoint splits (`754,073` train / `107,726` val / `215,450` test).
- Quarantined 3,002 contradictory clone rows and removed 39,771 exact duplicate rows.
- Established strict firewalls separating `raw_text_packaging` (278 feats), `strict_packaging` (289 feats), and `extended_metadata` (439 feats).
- Achieved baseline `0.9036` Macro F1 on untouched `test_bench` (20,000 products).
