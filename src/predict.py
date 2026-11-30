"""Single-product inference for the final NOVA model (used by app.py).

`prepare_products` turns raw package fields (as a user would type them, or as they appear in the raw OFF data) into the
processed columns the feature extractors expect, applying exactly the per-row steps of src/preprocessing.clean_and_split
(text normalisation + HTML stripping, nutrition sanitising, missingness / additive flags). Dataset-level steps
(deduplication, grouping) do not apply to a single product. Parity with the training data is checked by
tests/test_predict.py.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import NUTRITION_100G_COLS, _has_non_empty_list, normalize_text

MODEL_PATH = Path("results/demo_model/nova_final_lightgbm.joblib")
E_NUMBER_RE = re.compile(r"\be[\s-]?(\d{3}[a-z]?)\b", re.IGNORECASE)
RAW_COLS = ["product_name", "generic_name", "ingredients_text", "brands", "lang",
            "categories_tags", "countries_tags", "labels_tags", "additives_tags", *NUTRITION_100G_COLS]


def additives_from_text(ingredients_text: str) -> list[str]:
    """Approximate OFF additives_tags from explicit E-numbers in the ingredient text (e.g. 'E330' -> 'en:e330').
    OFF's own parser also maps additive *names* (e.g. 'citric acid'); that part is not reproduced here."""
    return sorted({f"en:e{m.lower()}" for m in E_NUMBER_RE.findall(ingredients_text or "")})


def prepare_products(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for c in RAW_COLS:
        if c not in df.columns:
            df[c] = np.nan if c.endswith("_100g") else None
    for c in ("categories_tags", "countries_tags", "labels_tags", "additives_tags"):
        df[c] = df[c].apply(lambda v: list(v) if isinstance(v, (list, np.ndarray)) else [])

    df["product_name_clean"] = normalize_text(df["product_name"])
    df["generic_name_clean"] = normalize_text(df["generic_name"])
    df["ingredients_text_clean"] = normalize_text(df["ingredients_text"])
    df["brands_clean"] = normalize_text(df["brands"])

    for col in NUTRITION_100G_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in [c for c in NUTRITION_100G_COLS if c != "energy_kcal_100g"]:
        df.loc[(df[col] < 0) | (df[col] > 100), col] = np.nan
    df.loc[(df["energy_kcal_100g"] < 0) | (df["energy_kcal_100g"] > 900), "energy_kcal_100g"] = np.nan
    df.loc[df["sugars_100g"] > (df["carbohydrates_100g"] + 0.5), "sugars_100g"] = np.nan
    df.loc[df["saturated_fat_100g"] > (df["fat_100g"] + 0.5), "saturated_fat_100g"] = np.nan
    salt_from_na = df["salt_100g"].isna() & df["sodium_100g"].notna()
    df.loc[salt_from_na, "salt_100g"] = (df.loc[salt_from_na, "sodium_100g"] * 2.5).clip(upper=100)

    df["has_ingredients_text"] = (df["ingredients_text_clean"] != "").astype(np.int8)
    df["has_product_name"] = (df["product_name_clean"] != "").astype(np.int8)
    df["has_categories"] = df["categories_tags"].apply(_has_non_empty_list).astype(np.int8)
    df["has_countries"] = df["countries_tags"].apply(_has_non_empty_list).astype(np.int8)
    df["has_brands"] = (df["brands_clean"] != "").astype(np.int8)
    df["has_nutrition"] = df[["energy_kcal_100g", "fat_100g", "carbohydrates_100g", "proteins_100g", "salt_100g"]].notna().any(axis=1).astype(np.int8)
    df["additives_tag_count"] = df["additives_tags"].apply(len).astype(np.int32)
    df["additives_known_zero"] = ((df["has_ingredients_text"] == 1) & (df["additives_tag_count"] == 0)).astype(np.int8)
    df["additives_unknown"] = ((df["has_ingredients_text"] == 0) & (df["additives_tag_count"] == 0)).astype(np.int8)
    return df


class NovaPredictor:
    """Final S6 text-informed LightGBM: text model (ingredients TF-IDF + category/country tags, calibrated LinearSVC)
    -> its 4 class probabilities are appended to the structured features (package, categories, countries, name, brand,
    labels, language) -> LightGBM."""

    def __init__(self, path: Path = MODEL_PATH) -> None:
        b = joblib.load(path)
        self.text_builder, self.text_clf = b["text_builder"], b["text_clf"]
        self.struct, self.lgbm = b["struct_extractor"], b["lgbm"]
        self.meta = b["meta"]
        self.feature_names = list(self.struct.feature_names_out_) + [f"text_model_p_nova{k}" for k in range(1, 5)]

    def features(self, prepared: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p_text = self.text_clf.predict_proba(self.text_builder.transform(prepared)).astype(np.float32)
        X = np.hstack([self.struct.transform(prepared), p_text]).astype(np.float32)
        return X, p_text

    def predict(self, raw: pd.DataFrame) -> dict[str, Any]:
        prepared = prepare_products(raw)
        X, p_text = self.features(prepared)
        proba = self.lgbm.predict_proba(X)
        return {"proba": proba, "pred": proba.argmax(axis=1) + 1, "text_proba": p_text, "X": X, "prepared": prepared}
