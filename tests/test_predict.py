"""Demo-app inference parity: raw package fields -> src.predict -> must match the evaluated final (S6) model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.predict import MODEL_PATH, RAW_COLS, NovaPredictor, additives_from_text

FINAL_PRED = Path("results/v2_200k_extended_metadata_texttags/test_predictions_and_probas.npz")  # S6 = final model


def test_additives_from_text():
    assert additives_from_text("water, sugar, acid (E330), e-202, E 150d, colour") == ["en:e150d", "en:e202", "en:e330"]
    assert additives_from_text("") == []


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="run train_demo_model.py first")
def test_app_inference_path_matches_evaluated_model():
    test = pd.read_parquet("data/processed/test_bench.parquet").head(1000)
    out = NovaPredictor().predict(test[[c for c in RAW_COLS if c in test.columns]])
    ref = np.load(FINAL_PRED)
    assert np.array_equal(ref["y_test"][:1000], test["nova_group"].to_numpy())
    agree = (out["pred"] == ref["p_lgbm_test"][:1000].argmax(1) + 1).mean()
    assert agree >= 0.999, f"app predictions diverge from evaluated model ({agree:.4f})"
    assert np.allclose(out["proba"].sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="run train_demo_model.py first")
def test_single_product_from_user_input():
    raw = pd.DataFrame([{"product_name": "Cola", "ingredients_text": "carbonated water, sugar, colour (E150d), phosphoric acid, "
                         "natural flavourings, caffeine", "categories_tags": ["en:beverages", "en:sodas"],
                         "countries_tags": ["en:united-kingdom"], "additives_tags": ["en:e150d", "en:e338"],
                         "energy_kcal_100g": 42, "sugars_100g": 10.6, "carbohydrates_100g": 10.6}])
    out = NovaPredictor().predict(raw)
    assert out["pred"][0] == 4
