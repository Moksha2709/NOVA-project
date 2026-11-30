# FINAL_VERIFICATION.md

Generated 2026-11-30 from a real run of `python -m pytest tests -v` (Python 3.14.4).

**Result: 30 passed, 1 warning in 18.98s**

| Test file | Test | Result |
|---|---|---|
| `tests/test_pipeline.py` | `test_html_stripping_removes_markup` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_no_target_or_oracle_columns_in_features` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_raw_text_packaging_excludes_off_additives_tags_and_metadata` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_strict_packaging_excludes_categories_brands_names` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_zero_group_barcode_and_near_duplicate_overlap_across_splits` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_benchmark_subsets_preserve_group_disjointness` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_extractor_fits_only_on_train_and_matches_dimensions` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_evaluation_metrics_and_class_ordering` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_validation_selected_model_and_calibration_artifacts` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_saved_pipeline_predicts_on_new_product` | ✅ PASSED |
| `tests/test_pipeline.py` | `test_no_duplicate_zero_variance_features_in_raw_text` | ✅ PASSED |
| `tests/test_predict.py` | `test_additives_from_text` | ✅ PASSED |
| `tests/test_predict.py` | `test_app_inference_path_matches_evaluated_model` | ✅ PASSED |
| `tests/test_predict.py` | `test_single_product_from_user_input` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_sparse_text_builder_fit_transform_dimensions` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_sparse_text_builder_transform_does_not_refit` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_sparse_text_builder_col_count_stable_across_calls` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_enhanced_structured_extractor_all_modes` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_enhanced_structured_extractor_no_refit_on_transform` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_enhanced_structured_no_target_leakage` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_ece_perfect_calibration` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_ece_worst_case_calibration` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_scer_zero_for_adjacent_errors_only` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_scer_nonzero_for_severe_error` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_v2_bench_test_results_completeness` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_v2_abstention_coverage_monotone` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_bootstrap_ci_significance` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_missingness_robustness_all_scenarios_present` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_all_models_results_cover_problem_statement` | ✅ PASSED |
| `tests/test_v2_hybrid.py` | `test_scaleup_sample_disjoint_from_test` | ✅ PASSED |

## What is covered

- **Leakage / splits:** zero shared barcodes, groups and ingredient skeletons between train/val/test (full and benchmark splits), and between the 200k training sample used for the final models and the val/test sets; no OFF oracle column in any feature regime.
- **Feature extraction:** extractors are fitted on train only and never refit on transform; stable dimensions; no NaN/Inf.
- **Metrics:** accuracy/F1, ECE, severe-error rate (SCER) correctness on constructed cases.
- **Results integrity:** every required model and every required metric is present in `results/ALL_MODELS_RESULTS.csv`, exactly one validation-selected model per stage; bootstrap gain CI excludes 0; abstention coverage is monotone.
- **One training size:** every main-result model (required benchmark and hybrid) is trained on the same 200k sample.
- **Demo app:** the app's inference path (raw package fields -> features -> saved model) reproduces the evaluated final model's test predictions.

Rerun: `python -m pytest tests/`
