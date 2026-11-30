# Changelog — NOVA Food Classification Project Optimization

All notable changes and optimization milestones for this project are documented in this file.

## [V3.3.0] - 2026-11-30 — LaTeX report in plain English

### Changed
- The report is now written in LaTeX (`report/Final_Report.tex`, built by `make_latex_report.py` / `run_stage9_report.py`)
  in plain, everyday English: short sentences, terms explained on first use. All numbers are read from the result files.
- Adds a contents page, a team title page, references, exact cleaning counts (7 database-computed columns dropped,
  35,074 impossible nutrition values set to missing), and the 70k scale reference as an appendix.

### Removed
- The old fpdf report generator (`src/report_generator.py`); it remains in the git history.

## [V3.2.1] - 2026-11-30 — Repository cleanup

### Removed
- Exploratory / superseded scripts not used by the pipeline: `consolidate_results.py`, `run_verification.py`,
  `run_v2_fullscale.py`, `run_phase1_audit.py`, `run_mlp_lgbm.py`, `run_lgbm_optuna_fast.py`, `run_stage5b_fast.py`,
  `run_stage5b_improvements.py`.
- Stale outputs superseded by `results/ALL_MODELS_RESULTS.csv` and the final-model analyses: `results/FINAL_RESULTS.csv`,
  `PER_CLASS_RESULTS.csv`, `EXPERIMENT_LOG.csv`, `HYPERPARAMETERS.json`, `results/round1_exploratory/`, `results/improvements/`,
  root `DATASET_STATISTICS.json` / `FEATURE_PROVENANCE.csv`, and the unused full-dataset model files in `results/best_model/`.
- All removed files remain available in the git history.

## [V3.2.0] - 2026-11-30 — One training size: required benchmark re-run at 200k

### Added
- `run_required_200k.py`: the required benchmark (DT, RF, LR, PCA+LR, AdaBoost, sklearn GB, XGBoost, LightGBM, CatBoost,
  soft-voting, baseline) re-tuned and evaluated on the same 200k sample as the hybrid models (same grids and 3-fold group CV
  as before), plus the information-source experiments / ablation and the 2D projections at 200k (`results/required_200k/`).
- Every required model improves at 200k (+0.004 to +0.016); best required model is now LightGBM (test macro F1 0.9152).
  Decision tree re-tuned: depth 16, ccp_alpha 5e-5 (was depth 12, 1e-4 at 70k).
- Bootstrap: hybrid architecture vs best required model at the same size +0.0263 (95% CI +0.0219 to +0.0309).

### Changed
- All main results (report, README, results table, figures 08-11, 14, 15, 22, 23, notebooks) now use the 200k required benchmark;
  the 70k runs are an Appendix "scale reference" (R1 = required benchmark, R2 = hybrid, formerly "S2").
- Test `test_all_models_results_cover_problem_statement` now asserts that every main-result model is trained on 200k.

## [V3.1.0] - 2026-11-30 — Final-model analysis, S6 final model, demo app

### Added
- **S6** (`run_v2_200k.py --feature-mode extended_metadata --text-tags`): S5 + product name, brand frequency, labels,
  language. Validation 0.9703 > S5's 0.9695 → **new final model: S6 text-informed LightGBM, test macro F1 0.9699**
  (gain over S5 marginal: +0.0010, 95% CI −0.0001…+0.0021). Single model, ~20× faster than the blend.
- `run_final_analysis.py`: SHAP of the final model (rediscovers OFF's NOVA-4 markers E322/E471/E412/E415/E440), stress test
  through the app's input path, calibration/abstention, and a label-noise analysis (2.2% of identical products carry
  conflicting labels; 24 of 40 inspected high-confidence errors fit the NOVA definition better than the label —
  `results/label_noise_examples.csv` with a reason for each).
- Finding: every product without categories is NOVA 4 in OFF's data; the category model learns this shortcut (0.588 without
  categories) although its category gain is genuine (+0.028 on products with categories). The app warns when no category is given.
- Streamlit demo app (`app.py`, `src/predict.py`, `train_demo_model.py`, `make_demo_examples.py`) using the saved final model;
  parity test: app input path reproduces the evaluated model's test predictions exactly.

### Changed
- Report sections 7-10, README, notebooks, results table (49 models), bootstrap, robustness and figures 22-29 updated to S6.

## [V3.0.0] - 2026-11-30 — 200k scale-up, category/country regime, consistent deliverables

### Added
- `run_v2_200k.py`: hybrid pipeline on a 200k group-preserving training sample (same val_bench/test_bench as before),
  config fixed to the validation-selected V2 settings; `--feature-mode`, `--text-tags`, `--reuse-text-ckpt`; checkpointed text branch;
  real inference times for blends; leakage assertions at start-up.
- Results: S3 packaging-only 200k (test macro F1 0.9415), S4 + category/country (0.9677), S5 + category tags in text model
  (**0.9690, final, validation-selected 5-model blend**).
- `build_all_results.py` -> `results/ALL_MODELS_RESULTS.csv/.md`: one table, 42 models, every required metric.
- `run_final_bootstrap.py` -> paired group bootstrap (B=1000): 70k->200k +0.0096 [+0.0057, +0.0133]; +category +0.0263
  [+0.0220, +0.0308]; S5 vs S4 not significant.
- `run_final_robustness.py` (subgroups for final models), `make_final_plots.py` (figures 22-24),
  `results/final_model_metadata.json`, 2 new tests (result completeness, 200k sample disjointness).

### Changed
- `Final_Report.pdf` regenerated from saved results only (previous version still showed 0.9013 as best and omitted V2);
  sections follow the problem statement's checklist; DT depth/pruning justification, PCA on the correct 278 features,
  per-class tables and confusion matrices for every model, verified error-analysis examples, expanded limitations.
- README rewritten: correct numbers (previous per-class table and train times did not match the CSVs), full run order,
  environment; `requirements.txt` adds torch, cleanlab, optuna, pillow.
- Model selection is strictly by validation: the previous "+ThresholdAdj" headline (chosen by test score) is no longer used.
- Notebooks rebuilt as executed results walkthroughs (previously empty stubs).

### Fixed
- 6 failing tests (stale attribute/argument names, wrong expectations); `FINAL_VERIFICATION.md` now generated from a real
  pytest run (27 passed). Previously it claimed 21/21 while 6 tests failed.
- Subgroup macro F1 for products without ingredients now averages only the classes present (was artificially ~0.5).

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
