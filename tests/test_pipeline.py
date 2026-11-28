"""Automated scientific verification & anti-leakage test suite (Second-Round Audited)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluation import NOVA_CLASSES, evaluate_predictions
from src.feature_engineering import PackagingFeatureExtractor
from src.preprocessing import build_ingredient_skeleton, normalize_text

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def test_html_stripping_removes_markup():
    raw = pd.Series(['<span class="allergen">Wheat</span> flour, sugar &amp; salt'])
    cleaned = normalize_text(raw)
    assert "<span" not in cleaned.iloc[0]
    assert "allergen" not in cleaned.iloc[0]
    assert "wheat" in cleaned.iloc[0]
    assert "&" in cleaned.iloc[0]


def test_no_target_or_oracle_columns_in_features():
    train_df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(500)
    for mode in ("raw_text_packaging", "strict_packaging", "extended_metadata"):
        ext = PackagingFeatureExtractor(feature_mode=mode, as_dataframe=True)
        X = ext.fit_transform(train_df)
        cols_lower = [c.lower() for c in X.columns]
        forbidden = [
            "nova",
            "nutriscore",
            "ecoscore",
            "with_sweeteners",
            "with_non_nutritive_sweeteners",
            "known_ingredients",
            "unknown_ingredients",
            "ingredients_from_palm_oil",
            "popularity_key",
            "scans_n",
            "tfidf_ingr__span",
            "tfidf_ingr__class_allergen",
            "en_undefined",
        ]
        for bad in forbidden:
            assert not any(bad in c for c in cols_lower), f"Forbidden/leaked feature '{bad}' found in {mode}"


def test_raw_text_packaging_excludes_off_additives_tags_and_metadata():
    train_df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(500)
    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=True)
    X = ext.fit_transform(train_df)
    for forbidden_prefix in (
        "add__",
        "additives_tag_count",
        "additives_known_zero",
        "has_colour_additive",
        "cat__",
        "country__",
        "label__",
        "lang__",
        "tfidf_name__",
        "brand_freq",
        "product_name_len",
    ):
        assert not any(c.startswith(forbidden_prefix) or c == forbidden_prefix for c in X.columns), (
            f"OFF-parsed or metadata feature '{forbidden_prefix}' leaked into raw_text_packaging!"
        )


def test_strict_packaging_excludes_categories_brands_names():
    train_df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(500)
    ext = PackagingFeatureExtractor(feature_mode="strict_packaging", as_dataframe=True)
    X = ext.fit_transform(train_df)
    for prefix in ("cat__", "country__", "label__", "lang__", "tfidf_name__", "brand_freq", "product_name_len"):
        assert not any(c.startswith(prefix) or c == prefix for c in X.columns), f"Extended feature '{prefix}' leaked into strict_packaging!"


def test_zero_group_barcode_and_near_duplicate_overlap_across_splits():
    cols = ["code", "split_group_id", "ingr_skeleton"]
    train_df = pd.read_parquet(PROCESSED_DIR / "train_full.parquet", columns=cols)
    val_df = pd.read_parquet(PROCESSED_DIR / "val_full.parquet", columns=cols)
    test_df = pd.read_parquet(PROCESSED_DIR / "test_full.parquet", columns=cols)

    tr_c, va_c, te_c = set(train_df["code"]), set(val_df["code"]), set(test_df["code"])
    assert len(tr_c & va_c) == 0 and len(tr_c & te_c) == 0 and len(va_c & te_c) == 0

    tr_g, va_g, te_g = set(train_df["split_group_id"]), set(val_df["split_group_id"]), set(test_df["split_group_id"])
    assert len(tr_g & va_g) == 0 and len(tr_g & te_g) == 0 and len(va_g & te_g) == 0

    tr_sk = set(train_df.loc[train_df["ingr_skeleton"].str.len() >= 20, "ingr_skeleton"])
    va_sk = set(val_df.loc[val_df["ingr_skeleton"].str.len() >= 20, "ingr_skeleton"])
    te_sk = set(test_df.loc[test_df["ingr_skeleton"].str.len() >= 20, "ingr_skeleton"])
    assert len(tr_sk & va_sk) == 0 and len(tr_sk & te_sk) == 0 and len(va_sk & te_sk) == 0


def test_benchmark_subsets_preserve_group_disjointness():
    tr_b = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet", columns=["code", "split_group_id"])
    va_b = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet", columns=["code", "split_group_id"])
    te_b = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet", columns=["code", "split_group_id"])

    assert set(tr_b["split_group_id"]).isdisjoint(set(va_b["split_group_id"]))
    assert set(tr_b["split_group_id"]).isdisjoint(set(te_b["split_group_id"]))
    assert set(va_b["split_group_id"]).isdisjoint(set(te_b["split_group_id"]))


def test_extractor_fits_only_on_train_and_matches_dimensions():
    train_df = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet").head(400).copy()
    test_df = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet").head(200).copy()
    test_df.loc[test_df.index[0], "energy_kcal_100g"] = 999.0
    test_df.loc[test_df.index[0], "ingredients_text_clean"] = "uniqueunlikelytokenxyz"

    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=True)
    X_tr = ext.fit_transform(train_df)
    med_before = dict(ext.nutr_medians_)
    X_te = ext.transform(test_df)
    assert ext.nutr_medians_ == med_before
    assert X_tr.shape[1] == X_te.shape[1]
    assert list(X_tr.columns) == list(X_te.columns)
    assert "tfidf_ingr__uniqueunlikelytokenxyz" not in X_te.columns


def test_evaluation_metrics_and_class_ordering():
    y_true = np.array([1, 2, 3, 4, 1, 2, 3, 4])
    y_pred = np.array([1, 2, 3, 4, 1, 3, 3, 4])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.8, 0.05, 0.05],
            [0.05, 0.1, 0.8, 0.05],
            [0.05, 0.05, 0.1, 0.8],
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.3, 0.5, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.1, 0.8],
        ]
    )
    res = evaluate_predictions("test_model", y_true, y_pred, y_proba, 0.1, 0.01, classes=NOVA_CLASSES)
    assert res["accuracy"] == pytest.approx(0.875)
    assert 0.0 <= res["macro_f1"] <= 1.0
    assert 0.0 <= res["roc_auc_ovr_macro"] <= 1.0
    assert res["brier_score"] >= 0.0
    assert np.asarray(res["confusion_matrix"]).shape == (4, 4)


def test_validation_selected_model_and_calibration_artifacts():
    val_csv = RESULTS_DIR / "validation_metrics.csv"
    meta_path = RESULTS_DIR / "best_model" / "best_model_metadata.json"
    cal_path = RESULTS_DIR / "calibration_summary.json"
    if not (val_csv.exists() and meta_path.exists() and cal_path.exists()):
        pytest.skip("Validation-selected benchmark artifacts not yet generated.")

    val_df = pd.read_csv(val_csv)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)

    assert meta["best_benchmark_model"] == val_df.iloc[0]["model"]
    assert "val_brier_uncalibrated" in cal and "test_brier_after_val_calibration" in cal


def test_saved_pipeline_predicts_on_new_product():
    model_path = RESULTS_DIR / "best_model" / "best_benchmark_model.joblib"
    ext_path = RESULTS_DIR / "best_model" / "raw_text_feature_extractor.joblib"
    if not (model_path.exists() and ext_path.exists()):
        pytest.skip("Benchmark artifacts not yet generated.")

    model = joblib.load(model_path)
    ext = joblib.load(ext_path)
    sample_raw = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet").head(10)
    X_new = ext.transform(sample_raw)
    if isinstance(X_new, pd.DataFrame):
        X_new = X_new.to_numpy(dtype=np.float32)

    preds = np.asarray(model.predict(X_new)).ravel()
    probs = np.asarray(model.predict_proba(X_new))
    assert probs.shape == (10, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert set(np.unique(preds)).issubset({1, 2, 3, 4})


def test_no_duplicate_zero_variance_features_in_raw_text():
    p = PROCESSED_DIR / "X_train_raw_text.parquet"
    if not p.exists():
        pytest.skip("Raw-text benchmark parquet not yet generated.")
    X_tr = pd.read_parquet(p)
    stds = X_tr.std()
    assert (stds == 0).sum() == 0, f"Zero-variance features found: {list(stds[stds == 0].index)}"
