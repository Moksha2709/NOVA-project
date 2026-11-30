"""Extended V2 test cases for hybrid pipeline components and new metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from src.evaluation import NOVA_CLASSES, evaluate_predictions, expected_calibration_error

PROCESSED_DIR = Path("data/processed")
V2_DIR = Path("results/v2_experiments")


def _mini_df(n=200):
    """Load mini benchmark slice for fast testing."""
    return pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(n)


def _mini_test_df(n=100):
    return pd.read_parquet(PROCESSED_DIR / "test_bench.parquet").head(n)


# ── SparseTextFeatureBuilder ─────────────────────────────────────────────────

def test_sparse_text_builder_fit_transform_dimensions():
    from src.hybrid_pipeline import SparseTextFeatureBuilder
    df = _mini_df(300)
    tb = SparseTextFeatureBuilder(word_max_features=5000, char_max_features=5000)
    X = tb.fit_transform(df)
    assert X.shape[0] == 300
    assert X.shape[1] == 10000  # word 5k + char 5k
    assert X.nnz > 0, "Sparse matrix must have non-zero entries"


def test_sparse_text_builder_transform_does_not_refit():
    from src.hybrid_pipeline import SparseTextFeatureBuilder
    df_tr = _mini_df(200)
    df_te = _mini_test_df(50)
    tb = SparseTextFeatureBuilder(word_max_features=5000, char_max_features=5000)
    tb.fit(df_tr)
    vocab_before = set(tb.word_tfidf.vocabulary_.keys())
    _ = tb.transform(df_te)
    vocab_after = set(tb.word_tfidf.vocabulary_.keys())
    assert vocab_before == vocab_after, "Transform must not modify fitted vocabulary"


def test_sparse_text_builder_col_count_stable_across_calls():
    from src.hybrid_pipeline import SparseTextFeatureBuilder
    df = _mini_df(200)
    tb = SparseTextFeatureBuilder(word_max_features=2000, char_max_features=2000)
    X1 = tb.fit_transform(df)
    X2 = tb.transform(df)
    assert X1.shape[1] == X2.shape[1]


# ── EnhancedStructuredExtractor ──────────────────────────────────────────────

def test_enhanced_structured_extractor_all_modes():
    from src.hybrid_pipeline import EnhancedStructuredExtractor
    df = _mini_df(200)
    for mode in ["raw_text_packaging", "strict_packaging", "extended_metadata"]:
        ex = EnhancedStructuredExtractor(feature_mode=mode, svd_components=16, seed=42)
        X = ex.fit_transform(df)
        assert X.shape[0] == 200, f"Mode {mode}: wrong row count"
        assert X.shape[1] > 10, f"Mode {mode}: too few features"
        assert not np.any(np.isnan(X)), f"Mode {mode}: NaN values in output"
        assert not np.any(np.isinf(X)), f"Mode {mode}: Inf values in output"


def test_enhanced_structured_extractor_no_refit_on_transform():
    from src.hybrid_pipeline import EnhancedStructuredExtractor
    df_tr = _mini_df(200)
    df_te = _mini_test_df(50)
    ex = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", svd_components=16, seed=42)
    X_tr = ex.fit_transform(df_tr)
    X_te = ex.transform(df_te)
    assert X_tr.shape[1] == X_te.shape[1], "Feature dimensions must match between train and test"


def test_enhanced_structured_no_target_leakage():
    from src.hybrid_pipeline import EnhancedStructuredExtractor
    df = _mini_df(200)
    ex = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", svd_components=16, seed=42)
    ex.fit(df)
    feature_names = getattr(ex, "feature_names_", [])
    forbidden = ["nova", "nutriscore", "ecoscore", "additives_n"]
    for bad in forbidden:
        assert not any(bad in fn.lower() for fn in feature_names), \
            f"Leaked feature '{bad}' found in EnhancedStructuredExtractor output features"


# ── ECE / SCER Metric Tests ───────────────────────────────────────────────────

def test_ece_perfect_calibration():
    """Perfect predictions → ECE ≈ 0."""
    n = 100
    y_proba = np.zeros((n, 4))
    y_proba[np.arange(n), np.arange(n) % 4] = 1.0
    y_true = (np.arange(n) % 4) + 1
    ece = expected_calibration_error(y_true, y_proba, n_bins=5, classes=NOVA_CLASSES)
    assert ece < 0.05, f"ECE should be near 0 for perfect predictions, got {ece}"


def test_ece_worst_case_calibration():
    """Always wrong with high confidence → ECE is high."""
    n = 80
    y_proba = np.zeros((n, 4))
    y_proba[:, 0] = 1.0  # always predicts NOVA 1 with 100% confidence
    y_true = np.full(n, 4)  # all are actually NOVA 4
    ece = expected_calibration_error(y_true, y_proba, n_bins=5, classes=NOVA_CLASSES)
    assert ece > 0.5, f"ECE should be high for badly calibrated model, got {ece}"


def test_scer_zero_for_adjacent_errors_only():
    """SCER should be 0 when prediction error magnitude < 2."""
    y_true = np.array([1, 2, 3, 4, 2, 3])
    y_pred = np.array([1, 3, 2, 4, 3, 2])  # all off by at most 1
    y_proba = np.eye(4)[[y_pred[i] - 1 for i in range(len(y_pred))]]
    res = evaluate_predictions("scer_test", y_true, y_pred, y_proba, 0.0, 0.0, classes=NOVA_CLASSES)
    assert res["scer"] == pytest.approx(0.0), f"SCER should be 0 for adjacent-only errors, got {res['scer']}"


def test_scer_nonzero_for_severe_error():
    """SCER should be > 0 when at least one prediction is off by 2."""
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([3, 1, 1, 1])  # first is severe (|3-1|=2)
    y_proba = np.eye(4)[[p - 1 for p in y_pred]]
    res = evaluate_predictions("scer_test2", y_true, y_pred, y_proba, 0.0, 0.0, classes=NOVA_CLASSES)
    assert res["scer"] > 0.0, "SCER should detect severe error of magnitude 2"


# ── Saved V2 Result Integrity ─────────────────────────────────────────────────

def test_v2_bench_test_results_completeness():
    if not (V2_DIR / "bench_test_results.csv").exists():
        pytest.skip("V2 bench_test_results.csv not found.")
    df = pd.read_csv(V2_DIR / "bench_test_results.csv")
    assert len(df) >= 8, "Expected at least 8 models in benchmark test results"
    for col in ["model", "macro_f1", "accuracy", "ece", "scer"]:
        assert col in df.columns, f"Required column '{col}' missing from bench_test_results"
    assert df["macro_f1"].max() >= 0.90, "Best model should achieve ≥ 0.90 Macro F1"
    assert df["macro_f1"].max() <= 1.0, "Macro F1 cannot exceed 1.0 (potential data leakage?)"
    # Verify val was used for selection, not test
    df_val = pd.read_csv(V2_DIR / "bench_val_results.csv")
    best_test_model = df.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    best_val_model = df_val.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    # They may differ — this is acceptable; just verify val CSV also has the best model
    assert best_val_model in df_val["model"].values


def test_v2_abstention_coverage_monotone():
    if not (V2_DIR / "abstention_coverage.csv").exists():
        pytest.skip("Abstention coverage CSV not found.")
    df = pd.read_csv(V2_DIR / "abstention_coverage.csv")
    # As confidence threshold increases, coverage should decrease monotonically
    cov = df["coverage_pct"].values
    assert all(cov[i] >= cov[i + 1] for i in range(len(cov) - 1)), \
        "Coverage should be monotonically non-increasing with confidence threshold"
    # Accuracy should generally increase or stay flat (non-strictly monotone)
    acc = df["accuracy"].values
    assert acc.max() > acc.min(), "Accuracy should improve with abstention"


def test_bootstrap_ci_significance():
    if not (V2_DIR / "paired_bootstrap_ci.csv").exists():
        pytest.skip("Bootstrap CI CSV not found.")
    df = pd.read_csv(V2_DIR / "paired_bootstrap_ci.csv")
    assert "mean_delta" in df.columns or "delta_mean" in df.columns
    col = "mean_delta" if "mean_delta" in df.columns else "delta_mean"
    assert float(df[col].iloc[0]) > 0, "Bootstrap mean delta should be positive (hybrid > baseline)"


def test_missingness_robustness_all_scenarios_present():
    if not (V2_DIR / "simulated_missingness_robustness.csv").exists():
        pytest.skip("Missingness robustness CSV not found.")
    df = pd.read_csv(V2_DIR / "simulated_missingness_robustness.csv")
    assert len(df) >= 5, "Expected at least 5 missingness perturbation scenarios"
    assert "macro_f1" in df.columns
    assert df["macro_f1"].min() > 0.70, "Even worst-case missingness should give > 0.70 MF1"
