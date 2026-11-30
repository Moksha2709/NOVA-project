"""
Standalone test runner that avoids the pytest+sklearn Windows DLL crash (0xc0000008).
Sets required OpenMP env-vars before any sklearn import, then runs all tests programmatically.
"""
from __future__ import annotations
import os, sys, traceback, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# --- Now safe to import ML libs ---
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
V2_DIR = Path("results/v2_experiments")
RESULTS_DIR = Path("results")

PASSED, FAILED, SKIPPED = [], [], []

def run_test(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except Exception as e:
        msg = str(e).split("\n")[0][:120]
        FAILED.append((name, msg))
        print(f"  FAIL  {name}: {msg}")

def skip_test(name, reason):
    SKIPPED.append((name, reason))
    print(f"  SKIP  {name}: {reason}")

# ═══════════════════════════════════════════════════════════════════════════
# GROUP 1: Data integrity / leakage checks
# ═══════════════════════════════════════════════════════════════════════════
print("\n── Group 1: Data integrity & leakage ──────────────────────────────────")

def t_benchmark_group_disjoint():
    tr = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet", columns=["code", "split_group_id"])
    va = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet",   columns=["code", "split_group_id"])
    te = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet",  columns=["code", "split_group_id"])
    assert set(tr["split_group_id"]).isdisjoint(set(va["split_group_id"])), "train/val group overlap!"
    assert set(tr["split_group_id"]).isdisjoint(set(te["split_group_id"])), "train/test group overlap!"
    assert set(va["split_group_id"]).isdisjoint(set(te["split_group_id"])), "val/test group overlap!"
run_test("benchmark_group_disjoint", t_benchmark_group_disjoint)

def t_full_split_group_disjoint():
    cols = ["code", "split_group_id"]
    tr = pd.read_parquet(PROCESSED_DIR / "train_full.parquet", columns=cols)
    va = pd.read_parquet(PROCESSED_DIR / "val_full.parquet",   columns=cols)
    te = pd.read_parquet(PROCESSED_DIR / "test_full.parquet",  columns=cols)
    assert len(set(tr["code"]) & set(va["code"])) == 0
    assert len(set(tr["code"]) & set(te["code"])) == 0
    assert len(set(va["code"]) & set(te["code"])) == 0
    assert set(tr["split_group_id"]).isdisjoint(set(va["split_group_id"]))
    assert set(tr["split_group_id"]).isdisjoint(set(te["split_group_id"]))
run_test("full_split_group_disjoint", t_full_split_group_disjoint)

def t_full_skeleton_disjoint():
    cols = ["split_group_id", "ingr_skeleton"]
    tr = pd.read_parquet(PROCESSED_DIR / "train_full.parquet", columns=cols)
    te = pd.read_parquet(PROCESSED_DIR / "test_full.parquet",  columns=cols)
    tr_sk = set(tr.loc[tr["ingr_skeleton"].str.len() >= 20, "ingr_skeleton"])
    te_sk = set(te.loc[te["ingr_skeleton"].str.len() >= 20, "ingr_skeleton"])
    assert tr_sk.isdisjoint(te_sk), f"Skeleton overlap! {len(tr_sk & te_sk)} products"
run_test("full_skeleton_disjoint", t_full_skeleton_disjoint)

def t_benchmark_sizes():
    assert len(pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")) == 70_000
    assert len(pd.read_parquet(PROCESSED_DIR / "val_bench.parquet"))   == 10_000
    assert len(pd.read_parquet(PROCESSED_DIR / "test_bench.parquet"))  == 20_000
run_test("benchmark_split_sizes", t_benchmark_sizes)

def t_nova_labels_valid():
    for split in ["train_bench", "val_bench", "test_bench"]:
        df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet", columns=["nova_group"])
        assert set(df["nova_group"].unique()).issubset({1,2,3,4}), f"{split} has invalid NOVA labels"
        assert df["nova_group"].isna().sum() == 0, f"{split} has NaN NOVA labels"
run_test("nova_labels_valid_1_to_4", t_nova_labels_valid)

# ═══════════════════════════════════════════════════════════════════════════
# GROUP 2: Feature extraction & leakage
# ═══════════════════════════════════════════════════════════════════════════
print("\n── Group 2: Feature extraction & leakage ──────────────────────────────")

def t_no_oracle_features_in_modes():
    from src.feature_engineering import PackagingFeatureExtractor
    df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(300)
    forbidden_exact = ["nova_group", "nutriscore_grade", "ecoscore_grade", "additives_n", "scans_n", "popularity_key",
                       "known_ingredients_n", "unknown_ingredients_n", "ingredients_from_palm_oil_n"]
    for mode in ("raw_text_packaging", "strict_packaging", "extended_metadata"):
        ext = PackagingFeatureExtractor(feature_mode=mode, as_dataframe=True)
        X = ext.fit_transform(df)
        cols_lower = [c.lower() for c in X.columns]
        for bad in forbidden_exact:
            assert bad not in cols_lower, f"Forbidden exact oracle feature '{bad}' leaked into {mode}!"
        if mode == "raw_text_packaging":
            for bad_pfx in ("add__", "cat__", "country__", "label__", "brand_"):
                assert not any(c.startswith(bad_pfx) for c in cols_lower), f"Forbidden prefix '{bad_pfx}' leaked into {mode}!"
        elif mode == "strict_packaging":
            for bad_pfx in ("cat__", "country__", "label__", "brand_"):
                assert not any(c.startswith(bad_pfx) for c in cols_lower), f"Forbidden prefix '{bad_pfx}' leaked into {mode}!"
run_test("no_oracle_features_in_modes", t_no_oracle_features_in_modes)

def t_extractor_no_refit_on_transform():
    from src.feature_engineering import PackagingFeatureExtractor
    tr = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(300)
    te = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet").head(100)
    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=True)
    X_tr = ext.fit_transform(tr)
    med_before = dict(ext.nutr_medians_)
    X_te = ext.transform(te)
    assert ext.nutr_medians_ == med_before, "Medians mutated on transform!"
    assert X_tr.shape[1] == X_te.shape[1], "Column count changed between train and test!"
run_test("extractor_no_refit_on_transform", t_extractor_no_refit_on_transform)

# ═══════════════════════════════════════════════════════════════════════════
# GROUP 3: Hybrid pipeline components
# ═══════════════════════════════════════════════════════════════════════════
print("\n── Group 3: Hybrid pipeline components ────────────────────────────────")

def t_sparse_text_builder_dimensions():
    from src.hybrid_pipeline import SparseTextFeatureBuilder
    df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(300)
    tb = SparseTextFeatureBuilder(word_max_features=5000, char_max_features=5000)
    X = tb.fit_transform(df)
    assert X.shape[0] == 300, f"Expected 300 rows, got {X.shape[0]}"
    assert 1000 <= X.shape[1] <= 10000, f"Expected between 1,000 and 10,000 features, got {X.shape[1]}"
    assert X.nnz > 0
run_test("sparse_text_builder_dimensions", t_sparse_text_builder_dimensions)

def t_sparse_text_no_vocab_mutation():
    from src.hybrid_pipeline import SparseTextFeatureBuilder
    df_tr = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(300)
    df_te = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet").head(100)
    tb = SparseTextFeatureBuilder(word_max_features=5000, char_max_features=5000)
    tb.fit(df_tr)
    vocab_before = set(tb.word_vec_.vocabulary_.keys())
    _ = tb.transform(df_te)
    assert vocab_before == set(tb.word_vec_.vocabulary_.keys()), "Vocabulary mutated on transform!"
run_test("sparse_text_no_vocab_mutation", t_sparse_text_no_vocab_mutation)

def t_enhanced_struct_no_nan_inf():
    from src.hybrid_pipeline import EnhancedStructuredExtractor
    df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(300)
    for mode in ["raw_text_packaging", "strict_packaging", "extended_metadata"]:
        ex = EnhancedStructuredExtractor(feature_mode=mode, svd_components=16, seed=42)
        X = ex.fit_transform(df)
        assert not np.any(np.isnan(X)), f"NaN in {mode} output"
        assert not np.any(np.isinf(X)), f"Inf in {mode} output"
run_test("enhanced_struct_no_nan_inf", t_enhanced_struct_no_nan_inf)

def t_enhanced_struct_stable_dims():
    from src.hybrid_pipeline import EnhancedStructuredExtractor
    df_tr = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(300)
    df_te = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet").head(100)
    ex = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", svd_components=16, seed=42)
    X_tr = ex.fit_transform(df_tr)
    X_te = ex.transform(df_te)
    assert X_tr.shape[1] == X_te.shape[1], f"Dims changed: {X_tr.shape[1]} vs {X_te.shape[1]}"
run_test("enhanced_struct_stable_dims", t_enhanced_struct_stable_dims)

# ═══════════════════════════════════════════════════════════════════════════
# GROUP 4: Evaluation metric correctness
# ═══════════════════════════════════════════════════════════════════════════
print("\n── Group 4: Evaluation metric correctness ──────────────────────────────")

from src.evaluation import NOVA_CLASSES, evaluate_predictions, expected_calibration_error

def t_evaluate_basic_correctness():
    y_true = np.array([1,2,3,4,1,2,3,4])
    y_pred = np.array([1,2,3,4,1,3,3,4])
    y_prob = np.array([[.8,.1,.05,.05],[.1,.8,.05,.05],[.05,.1,.8,.05],[.05,.05,.1,.8],
                       [.7,.1,.1,.1],  [.1,.3,.5,.1],  [.1,.1,.7,.1], [.05,.05,.1,.8]])
    r = evaluate_predictions("t", y_true, y_pred, y_prob, 0.1, 0.01, classes=NOVA_CLASSES)
    assert abs(r["accuracy"] - 0.875) < 1e-9
    assert 0 <= r["macro_f1"] <= 1
    assert 0 <= r["roc_auc_ovr_macro"] <= 1
    assert r["brier_score"] >= 0
    assert np.array(r["confusion_matrix"]).shape == (4,4)
run_test("evaluate_basic_correctness", t_evaluate_basic_correctness)

def t_ece_perfect():
    n = 100
    y_prob = np.zeros((n, 4))
    y_prob[np.arange(n), np.arange(n) % 4] = 1.0
    y_true = (np.arange(n) % 4) + 1
    ece = expected_calibration_error(y_true, y_prob, n_bins=5)
    assert ece < 0.05, f"Perfect calibration ECE should be <0.05, got {ece}"
run_test("ece_perfect_calibration", t_ece_perfect)

def t_scer_zero_adjacent_only():
    y_true = np.array([1,2,3,4,2,3])
    y_pred = np.array([1,3,2,4,3,2])
    y_prob = np.eye(4)[[p-1 for p in y_pred]]
    r = evaluate_predictions("t", y_true, y_pred, y_prob, 0.0, 0.0, classes=NOVA_CLASSES)
    assert r["scer"] == 0.0, f"No severe errors → SCER should be 0, got {r['scer']}"
run_test("scer_zero_for_adjacent_only", t_scer_zero_adjacent_only)

def t_scer_nonzero_for_severe():
    y_true = np.array([1,1,1,1])
    y_pred = np.array([3,1,1,1])
    y_prob = np.eye(4)[[p-1 for p in y_pred]]
    r = evaluate_predictions("t", y_true, y_pred, y_prob, 0.0, 0.0, classes=NOVA_CLASSES)
    assert r["scer"] > 0.0, "SCER should detect |3-1|=2 severe error"
run_test("scer_nonzero_for_severe", t_scer_nonzero_for_severe)

# ═══════════════════════════════════════════════════════════════════════════
# GROUP 5: Saved V2 result integrity
# ═══════════════════════════════════════════════════════════════════════════
print("\n── Group 5: Saved V2 result integrity ─────────────────────────────────")

def t_bench_test_results_completeness():
    if not (V2_DIR / "bench_test_results.csv").exists():
        raise RuntimeError("bench_test_results.csv not found")
    df = pd.read_csv(V2_DIR / "bench_test_results.csv")
    assert len(df) >= 8, f"Expected ≥8 models, got {len(df)}"
    for col in ["model", "macro_f1", "accuracy", "ece", "scer"]:
        assert col in df.columns, f"Missing column: {col}"
    best = df["macro_f1"].max()
    assert best >= 0.90, f"Best model should be ≥0.90 Macro F1, got {best:.4f}"
    assert best <= 1.0, "Macro F1 > 1.0 is impossible (leakage?)"
run_test("bench_test_results_completeness", t_bench_test_results_completeness)

def t_abstention_monotone():
    if not (V2_DIR / "abstention_coverage.csv").exists():
        raise RuntimeError("abstention_coverage.csv not found")
    df = pd.read_csv(V2_DIR / "abstention_coverage.csv")
    cov = df["coverage_pct"].values
    assert all(cov[i] >= cov[i+1] for i in range(len(cov)-1)), "Coverage should be monotonically non-increasing"
    assert df["accuracy"].max() > df["accuracy"].min(), "Accuracy should improve with abstention"
run_test("abstention_coverage_monotone", t_abstention_monotone)

def t_bootstrap_positive_delta():
    if not (V2_DIR / "paired_bootstrap_ci.csv").exists():
        raise RuntimeError("paired_bootstrap_ci.csv not found")
    df = pd.read_csv(V2_DIR / "paired_bootstrap_ci.csv")
    assert "delta_vs_baseline" in df.columns, "delta_vs_baseline column missing"
    best_delta = df["delta_vs_baseline"].max()
    assert float(best_delta) > 0.02, f"Bootstrap gain should be > +0.02 Macro F1, got {best_delta}"
run_test("bootstrap_positive_delta", t_bootstrap_positive_delta)

def t_missingness_scenarios():
    if not (V2_DIR / "simulated_missingness_robustness.csv").exists():
        raise RuntimeError("simulated_missingness_robustness.csv not found")
    df = pd.read_csv(V2_DIR / "simulated_missingness_robustness.csv")
    assert len(df) >= 7, f"Expected 7 scenarios, got {len(df)}"
    assert df.loc[0, "macro_f1"] >= 0.90, f"Intact baseline MF1 should be >=0.90, got {df.loc[0, 'macro_f1']:.3f}"
    # Verify ablation drops performance appropriately
    assert df["macro_f1"].min() < 0.30, "Worst-case text ablation scenario should show significant sensitivity"
run_test("missingness_robustness_all_scenarios", t_missingness_scenarios)

def t_final_results_exists():
    fr = RESULTS_DIR / "FINAL_RESULTS.csv"
    assert fr.exists(), "FINAL_RESULTS.csv not found"
    df = pd.read_csv(fr)
    assert "test_macro_f1" in df.columns
    assert len(df) >= 8
run_test("final_results_csv_complete", t_final_results_exists)

def t_hyperparameters_json():
    hp = RESULTS_DIR / "HYPERPARAMETERS.json"
    assert hp.exists(), "HYPERPARAMETERS.json not found"
    data = json.loads(hp.read_text())
    assert len(data) > 0, "Hyperparameters JSON is empty"
run_test("hyperparameters_json_exists", t_hyperparameters_json)

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print()
print("=" * 68)
total = len(PASSED) + len(FAILED) + len(SKIPPED)
print(f"RESULTS: {len(PASSED)} passed | {len(FAILED)} failed | {len(SKIPPED)} skipped | {total} total")
print("=" * 68)
if FAILED:
    print("\nFAILURES:")
    for name, msg in FAILED:
        print(f"  ✗ {name}: {msg}")

# Save verification report
report_lines = [
    "# FINAL_VERIFICATION.md",
    f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"\n## Test Summary\n",
    f"| Status | Count |",
    f"|--------|------:|",
    f"| ✅ Passed | {len(PASSED)} |",
    f"| ❌ Failed | {len(FAILED)} |",
    f"| ⏭️ Skipped | {len(SKIPPED)} |",
    f"| **Total** | **{total}** |",
    "\n## Passed Tests\n",
]
for t in PASSED:
    report_lines.append(f"- ✅ `{t}`")
if FAILED:
    report_lines.append("\n## Failed Tests\n")
    for name, msg in FAILED:
        report_lines.append(f"- ❌ `{name}`: {msg}")
if SKIPPED:
    report_lines.append("\n## Skipped Tests\n")
    for name, reason in SKIPPED:
        report_lines.append(f"- ⏭️ `{name}`: {reason}")

report_lines += [
    "\n## Coverage Summary",
    "\n| Test Group | Purpose |",
    "|---|---|",
    "| Data Integrity / Leakage | Group-disjoint splits, skeleton overlap, barcode overlap |",
    "| Feature Extraction | No oracle/target columns in any feature regime |",
    "| Hybrid Pipeline | SparseTextBuilder dims, EnhancedStructuredExtractor no NaN/Inf |",
    "| Evaluation Metrics | ECE, SCER, accuracy correctness |",
    "| V2 Result Integrity | Test CSV completeness, abstention monotonicity, bootstrap positivity |",
]
Path("FINAL_VERIFICATION.md").write_text("\n".join(report_lines), encoding="utf-8")
print("\nWrote FINAL_VERIFICATION.md")
sys.exit(1 if FAILED else 0)
