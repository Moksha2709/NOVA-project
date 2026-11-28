"""Stage 4: Leakage-free feature engineering from packaging information."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROCESSED_DIR = Path("data/processed")

NUTRITION_BASE_COLS = [
    "energy_kcal_100g",
    "fat_100g",
    "saturated_fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
]

# Functional E-number prefixes/codes for additive classes (EU/Codex INS numbering)
ADDITIVE_CLASS_PATTERNS = {
    "has_colour_additive": re.compile(r":e1[0-8]\d"),
    "has_preservative_additive": re.compile(r":e2\d{2}"),
    "has_antioxidant_acid_additive": re.compile(r":e3\d{2}"),
    "has_emulsifier_additive": re.compile(r":e(?:322|43[2-6]|47[1-9]|48[1-3]|49[1-5])"),
    "has_thickener_stabilizer_additive": re.compile(r":e(?:40\d|41\d|42[0-5]|44\d|46\d|14\d{2})"),
    "has_phosphate_raising_additive": re.compile(r":e(?:339|34[01]|45[0-2]|50[0-3])"),
    "has_flavour_enhancer_additive": re.compile(r":e6[2-5]\d"),
    "has_sweetener_additive": re.compile(r":e(?:42[01]|95\d|96\d)"),
}

# Multilingual packaging ingredient keywords (EN / FR / DE / ES / IT / NL)
INGREDIENT_KEYWORD_PATTERNS = {
    "kw_sugar_syrup": re.compile(
        r"\b(?:sugar|sugars|sucre|sucres|zucker|azucar|zucchero|suiker|sucrose|fructose|glucose|dextrose|syrup|sirop|sirup|jarabe|maltodextrin|maltodextrine)\b"
    ),
    "kw_salt": re.compile(r"\b(?:salt|sel|salz|sal|sale|zout)\b"),
    "kw_refined_oil_fat": re.compile(
        r"\b(?:oil|oils|huile|huiles|ol|aceite|olio|olie|palm|palme|sunflower|tournesol|rapeseed|colza|hydrogenated|hydrogenee|margarine)\b"
    ),
    "kw_flavouring": re.compile(r"(?:flavour|flavor|arome|aromes|aroma|aromen|sabor|aromat)"),
    "kw_emulsifier_lecithin": re.compile(r"(?:emulsif|emulgator|lecithin|lecithine|diglycerid)"),
    "kw_stabilizer_thickener": re.compile(
        r"(?:stabilis|stabiliz|thicken|epaississ|verdick|xanthan|guar|carrageen|pectin|pectine|gelatin|gelatine)"
    ),
    "kw_modified_starch": re.compile(r"(?:modified.*starch|amidon modifi|modifizierte.*starke|almidon modificad)"),
    "kw_sweetener": re.compile(r"(?:sweetener|edulcorant|sussstoff|edulcorante|aspartam|sucralos|acesulfam|steviol)"),
    "kw_preservative": re.compile(r"(?:preservativ|conservat|konservier|sorbat|benzoat|nitrit|sulfite|sulphite)"),
    "kw_protein_isolate": re.compile(
        r"(?:protein isolate|whey|lactoserum|casein|gluten|hydrolys|hydrolyz|soy protein|milk powder|lait en poudre)"
    ),
    "kw_colour": re.compile(r"(?:colour|colorant|farbstoff|colorante)"),
    "kw_organic_bio": re.compile(r"\b(?:organic|biologique|bio|okologisch|ecologico)\b"),
}


def _extract_top_tags(series: pd.Series, top_k: int) -> list[str]:
    counter: Counter[str] = Counter()
    for tags in series:
        if isinstance(tags, (list, np.ndarray)):
            counter.update(tags)
    return [tag for tag, _ in counter.most_common(top_k)]


class PackagingFeatureExtractor:
    """Fit-on-train feature extractor organized into explicit packaging modalities."""

    def __init__(
        self,
        top_additives_k: int = 25,
        top_categories_k: int = 60,
        top_countries_k: int = 20,
        top_labels_k: int = 20,
        top_langs_k: int = 10,
        ingr_tfidf_max_features: int = 120,
        name_tfidf_max_features: int = 30,
    ) -> None:
        self.top_additives_k = top_additives_k
        self.top_categories_k = top_categories_k
        self.top_countries_k = top_countries_k
        self.top_labels_k = top_labels_k
        self.top_langs_k = top_langs_k
        self.ingr_tfidf_max_features = ingr_tfidf_max_features
        self.name_tfidf_max_features = name_tfidf_max_features

        self.nutr_medians_: dict[str, float] = {}
        self.ingredients_n_median_: float = 5.0
        self.top_additives_: list[str] = []
        self.top_categories_: list[str] = []
        self.cat_freq_: dict[str, float] = {}
        self.top_countries_: list[str] = []
        self.top_labels_: list[str] = []
        self.top_langs_: list[str] = []
        self.brand_freq_: dict[str, float] = {}
        self.ingr_tfidf_: TfidfVectorizer | None = None
        self.name_tfidf_: TfidfVectorizer | None = None
        self.feature_groups_: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> "PackagingFeatureExtractor":
        """Fit all statistics, vocabularies, and TF-IDF models strictly on training data."""
        for col in NUTRITION_BASE_COLS:
            med = float(df[col].median())
            self.nutr_medians_[col] = 0.0 if np.isnan(med) else med

        ing_n_med = float(df["ingredients_n"].median())
        self.ingredients_n_median_ = 0.0 if np.isnan(ing_n_med) else ing_n_med

        self.top_additives_ = _extract_top_tags(df["additives_tags"], self.top_additives_k)
        self.top_categories_ = _extract_top_tags(df["categories_tags"], self.top_categories_k)
        self.top_countries_ = _extract_top_tags(df["countries_tags"], self.top_countries_k)
        self.top_labels_ = _extract_top_tags(df["labels_tags"], self.top_labels_k)

        cat_counter: Counter[str] = Counter()
        for tags in df["categories_tags"]:
            if isinstance(tags, (list, np.ndarray)):
                cat_counter.update(tags)
        n_docs = max(len(df), 1)
        self.cat_freq_ = {k: v / n_docs for k, v in cat_counter.items()}

        lang_counts = df["lang"].fillna("unknown").value_counts()
        self.top_langs_ = list(lang_counts.head(self.top_langs_k).index)

        brand_counts = df["brands_clean"].fillna("").value_counts()
        self.brand_freq_ = {
            k: float(v / n_docs) for k, v in brand_counts.items() if k != ""
        }

        self.ingr_tfidf_ = TfidfVectorizer(
            max_features=self.ingr_tfidf_max_features,
            ngram_range=(1, 2),
            min_df=20,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b",
            dtype=np.float32,
        )
        self.ingr_tfidf_.fit(df["ingredients_text_clean"].fillna(""))

        self.name_tfidf_ = TfidfVectorizer(
            max_features=self.name_tfidf_max_features,
            ngram_range=(1, 1),
            min_df=20,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b",
            dtype=np.float32,
        )
        self.name_tfidf_.fit(df["product_name_clean"].fillna(""))

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a split into a float32 feature DataFrame and record feature group mappings."""
        groups: dict[str, list[str]] = {
            "nutrition": [],
            "additives": [],
            "ingredients": [],
            "categories": [],
            "metadata": [],
        }
        blocks: list[pd.DataFrame] = []

        # 1. Nutrition features
        nutr_dict: dict[str, np.ndarray] = {}
        nutr_dict["has_nutrition"] = df["has_nutrition"].to_numpy(dtype=np.float32)
        for col in NUTRITION_BASE_COLS:
            raw = df[col].to_numpy(dtype=np.float32)
            miss = np.isnan(raw).astype(np.float32)
            filled = np.where(miss == 1.0, self.nutr_medians_[col], raw).astype(np.float32)
            nutr_dict[col] = filled
            nutr_dict[f"{col}_missing"] = miss

        sugar = nutr_dict["sugars_100g"]
        carb = nutr_dict["carbohydrates_100g"]
        fat = nutr_dict["fat_100g"]
        sat_fat = nutr_dict["saturated_fat_100g"]
        prot = nutr_dict["proteins_100g"]
        kcal = nutr_dict["energy_kcal_100g"]
        salt = nutr_dict["salt_100g"]

        nutr_dict["sugar_to_carb_ratio"] = np.clip(sugar / (carb + 1e-3), 0.0, 1.5).astype(np.float32)
        nutr_dict["sat_fat_to_fat_ratio"] = np.clip(sat_fat / (fat + 1e-3), 0.0, 1.5).astype(np.float32)
        nutr_dict["macro_kcal_est"] = (fat * 9.0 + carb * 4.0 + prot * 4.0).astype(np.float32)
        nutr_dict["kcal_discrepancy"] = (kcal - nutr_dict["macro_kcal_est"]).astype(np.float32)
        nutr_dict["high_sugar_flag"] = (sugar >= 15.0).astype(np.float32)
        nutr_dict["high_salt_flag"] = (salt >= 1.5).astype(np.float32)

        nutr_df = pd.DataFrame(nutr_dict, index=df.index)
        groups["nutrition"] = list(nutr_df.columns)
        blocks.append(nutr_df)

        # 2. Additive features
        add_dict: dict[str, np.ndarray] = {
            "additives_tag_count": df["additives_tag_count"].to_numpy(dtype=np.float32),
            "additives_known_zero": df["additives_known_zero"].to_numpy(dtype=np.float32),
            "additives_unknown": df["additives_unknown"].to_numpy(dtype=np.float32),
            "with_sweeteners": df["with_sweeteners"].fillna(0).to_numpy(dtype=np.float32),
            "with_non_nutritive_sweeteners": df["with_non_nutritive_sweeteners"].fillna(0).to_numpy(dtype=np.float32),
        }
        add_joined = df["additives_tags"].apply(
            lambda x: " ".join(x) if isinstance(x, (list, np.ndarray)) else ""
        )
        for cls_name, pattern in ADDITIVE_CLASS_PATTERNS.items():
            add_dict[cls_name] = add_joined.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

        add_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["additives_tags"]]
        for tag in self.top_additives_:
            col_name = f"add__{tag.replace(':', '_')}"
            add_dict[col_name] = np.fromiter((1.0 if tag in s else 0.0 for s in add_sets), dtype=np.float32, count=len(df))

        add_df = pd.DataFrame(add_dict, index=df.index)
        groups["additives"] = list(add_df.columns)
        blocks.append(add_df)

        # 3. Ingredient features (engineered + TF-IDF)
        ing_text = df["ingredients_text_clean"].fillna("")
        has_ing = df["has_ingredients_text"].to_numpy(dtype=np.float32)
        ing_n_raw = df["ingredients_n"].to_numpy(dtype=np.float32)
        ing_n_filled = np.where(np.isnan(ing_n_raw), self.ingredients_n_median_, ing_n_raw).astype(np.float32)
        known_ing = df["known_ingredients_n"].fillna(0).to_numpy(dtype=np.float32)
        unknown_ing = df["unknown_ingredients_n"].fillna(0).to_numpy(dtype=np.float32)

        ing_dict: dict[str, np.ndarray] = {
            "has_ingredients_text": has_ing,
            "ingredient_text_len": ing_text.str.len().to_numpy(dtype=np.float32),
            "ingredient_comma_count": np.where(
                has_ing == 1.0, ing_text.str.count(",") + 1, 0
            ).astype(np.float32),
            "ingredients_n": ing_n_filled,
            "ingredients_n_missing": np.isnan(ing_n_raw).astype(np.float32),
            "known_ingredients_ratio": np.where(
                (known_ing + unknown_ing) > 0, known_ing / (known_ing + unknown_ing + 1e-6), 0.0
            ).astype(np.float32),
            "ingredients_from_palm_oil_n": df["ingredients_from_palm_oil_n"].fillna(0).to_numpy(dtype=np.float32),
            "has_parentheses_subingredients": ing_text.str.contains(r"\(", regex=True).to_numpy(dtype=np.float32),
            "has_percentage_listed": ing_text.str.contains(r"%", regex=True).to_numpy(dtype=np.float32),
        }
        for kw_name, pattern in INGREDIENT_KEYWORD_PATTERNS.items():
            ing_dict[kw_name] = ing_text.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

        ing_eng_df = pd.DataFrame(ing_dict, index=df.index)

        assert self.ingr_tfidf_ is not None
        ingr_mat = self.ingr_tfidf_.transform(ing_text).toarray().astype(np.float32)
        ingr_cols = [
            f"tfidf_ingr__{tok.replace(' ', '_')}"
            for tok in self.ingr_tfidf_.get_feature_names_out()
        ]
        ingr_tfidf_df = pd.DataFrame(ingr_mat, columns=ingr_cols, index=df.index)

        ing_full_df = pd.concat([ing_eng_df, ingr_tfidf_df], axis=1)
        groups["ingredients"] = list(ing_full_df.columns)
        blocks.append(ing_full_df)

        # 4. Category features
        cat_lists = df["categories_tags"]
        cat_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in cat_lists]
        cat_dict: dict[str, np.ndarray] = {
            "has_categories": df["has_categories"].to_numpy(dtype=np.float32),
            "n_categories": np.fromiter((float(len(s)) for s in cat_sets), dtype=np.float32, count=len(df)),
            "cat_max_freq": np.fromiter(
                (max((self.cat_freq_.get(t, 0.0) for t in s), default=0.0) for s in cat_sets),
                dtype=np.float32,
                count=len(df),
            ),
            "cat_mean_freq": np.fromiter(
                (float(np.mean([self.cat_freq_.get(t, 0.0) for t in s])) if s else 0.0 for s in cat_sets),
                dtype=np.float32,
                count=len(df),
            ),
        }
        for tag in self.top_categories_:
            col_name = f"cat__{tag.replace(':', '_').replace('-', '_')}"
            cat_dict[col_name] = np.fromiter((1.0 if tag in s else 0.0 for s in cat_sets), dtype=np.float32, count=len(df))

        cat_df = pd.DataFrame(cat_dict, index=df.index)
        groups["categories"] = list(cat_df.columns)
        blocks.append(cat_df)

        # 5. Country, brand, labels & product metadata features
        country_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["countries_tags"]]
        label_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["labels_tags"]]
        langs = df["lang"].fillna("unknown")

        meta_dict: dict[str, np.ndarray] = {
            "has_countries": df["has_countries"].to_numpy(dtype=np.float32),
            "n_countries": np.fromiter((float(len(s)) for s in country_sets), dtype=np.float32, count=len(df)),
            "has_brands": df["has_brands"].to_numpy(dtype=np.float32),
            "brand_freq": df["brands_clean"].map(lambda b: self.brand_freq_.get(b, 0.0)).to_numpy(dtype=np.float32),
            "has_product_name": df["has_product_name"].to_numpy(dtype=np.float32),
            "product_name_len": df["product_name_clean"].fillna("").str.len().to_numpy(dtype=np.float32),
            "n_labels": np.fromiter((float(len(s)) for s in label_sets), dtype=np.float32, count=len(df)),
            "n_allergens": np.fromiter(
                (float(len(x)) if isinstance(x, (list, np.ndarray)) else 0.0 for x in df["allergens_tags"]),
                dtype=np.float32,
                count=len(df),
            ),
        }
        for tag in self.top_countries_:
            col_name = f"country__{tag.replace(':', '_').replace('-', '_')}"
            meta_dict[col_name] = np.fromiter((1.0 if tag in s else 0.0 for s in country_sets), dtype=np.float32, count=len(df))
        for tag in self.top_labels_:
            col_name = f"label__{tag.replace(':', '_').replace('-', '_')}"
            meta_dict[col_name] = np.fromiter((1.0 if tag in s else 0.0 for s in label_sets), dtype=np.float32, count=len(df))
        for lcode in self.top_langs_:
            meta_dict[f"lang__{lcode}"] = (langs == lcode).to_numpy(dtype=np.float32)

        assert self.name_tfidf_ is not None
        name_mat = self.name_tfidf_.transform(df["product_name_clean"].fillna("")).toarray().astype(np.float32)
        name_cols = [f"tfidf_name__{tok}" for tok in self.name_tfidf_.get_feature_names_out()]

        meta_df = pd.concat(
            [pd.DataFrame(meta_dict, index=df.index), pd.DataFrame(name_mat, columns=name_cols, index=df.index)],
            axis=1,
        )
        groups["metadata"] = list(meta_df.columns)
        blocks.append(meta_df)

        self.feature_groups_ = groups
        X = pd.concat(blocks, axis=1).astype(np.float32)
        # Ensure unique column names if any punctuation collision occurred
        X.columns = pd.Index([f"{c}_{i}" if list(X.columns).count(c) > 1 else c for i, c in enumerate(X.columns)])
        return X


def build_benchmark_features(
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Fit PackagingFeatureExtractor on train_bench and transform train_bench and test_bench."""
    train_df = pd.read_parquet(processed_dir / "train_bench.parquet")
    test_df = pd.read_parquet(processed_dir / "test_bench.parquet")

    extractor = PackagingFeatureExtractor()
    extractor.fit(train_df)

    X_train = extractor.transform(train_df)
    X_test = extractor.transform(test_df)

    y_train = train_df["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_df["nova_group"].to_numpy(dtype=np.int64)

    X_train.to_parquet(processed_dir / "X_train_bench.parquet", index=False)
    X_test.to_parquet(processed_dir / "X_test_bench.parquet", index=False)
    np.save(processed_dir / "y_train_bench.npy", y_train)
    np.save(processed_dir / "y_test_bench.npy", y_test)
    joblib.dump(extractor, processed_dir / "feature_extractor.joblib")

    group_summary = {g: len(cols) for g, cols in extractor.feature_groups_.items()}
    with open(processed_dir / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(extractor.feature_groups_, f, indent=2)

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "group_counts": group_summary,
    }
