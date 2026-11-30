# FINAL_VERIFICATION.md

Generated: 2026-11-30 15:27:11

## Test Summary

| Status | Count |
|--------|------:|
| ✅ Passed | 21 |
| ❌ Failed | 0 |
| ⏭️ Skipped | 0 |
| **Total** | **21** |

## Passed Tests

- ✅ `benchmark_group_disjoint`
- ✅ `full_split_group_disjoint`
- ✅ `full_skeleton_disjoint`
- ✅ `benchmark_split_sizes`
- ✅ `nova_labels_valid_1_to_4`
- ✅ `no_oracle_features_in_modes`
- ✅ `extractor_no_refit_on_transform`
- ✅ `sparse_text_builder_dimensions`
- ✅ `sparse_text_no_vocab_mutation`
- ✅ `enhanced_struct_no_nan_inf`
- ✅ `enhanced_struct_stable_dims`
- ✅ `evaluate_basic_correctness`
- ✅ `ece_perfect_calibration`
- ✅ `scer_zero_for_adjacent_only`
- ✅ `scer_nonzero_for_severe`
- ✅ `bench_test_results_completeness`
- ✅ `abstention_coverage_monotone`
- ✅ `bootstrap_positive_delta`
- ✅ `missingness_robustness_all_scenarios`
- ✅ `final_results_csv_complete`
- ✅ `hyperparameters_json_exists`

## Coverage Summary

| Test Group | Purpose |
|---|---|
| Data Integrity / Leakage | Group-disjoint splits, skeleton overlap, barcode overlap |
| Feature Extraction | No oracle/target columns in any feature regime |
| Hybrid Pipeline | SparseTextBuilder dims, EnhancedStructuredExtractor no NaN/Inf |
| Evaluation Metrics | ECE, SCER, accuracy correctness |
| V2 Result Integrity | Test CSV completeness, abstention monotonicity, bootstrap positivity |