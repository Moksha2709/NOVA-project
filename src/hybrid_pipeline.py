"""
Hybrid Text + Structured Pipeline for NOVA Group Classification (Phases 4-8).

Implements:
  1. High-dimensional Unicode Word (1,2) + Char_wb (3,5) TF-IDF Text Branch (Branch A)
     preserving E-numbers (e322, e471) and non-Latin scripts.
  2. Enhanced Structured Feature Extractor (Branch B) with ingredient ordering cues,
     non-Latin indicators, complete missingness flags, conservative nutrition cleaning,
     and train-fit TruncatedSVD semantic text projections.
  3. Leak-free 5-fold StratifiedGroupKFold OOF probability generation for Branch A.
  4. Hybrid soft-voting fusion, OOF stacking, constrained class-multiplier optimization,
     and 2-stage hierarchical classification (all tuned strictly on validation/OOF).
"""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.evaluation import NOVA_CLASSES
from src.feature_engineering import (
    CULINARY_KEYWORD_PATTERN,
    EXCLUDED_CATEGORIES,
    EXCLUDED_LABEL_SUBSTRINGS,
    INGREDIENT_KEYWORD_PATTERNS,
    MULTILINGUAL_STOPWORDS,
    NUTRITION_BASE_COLS,
    RAW_ADDITIVE_SYNONYM_PATTERNS,
    RAW_ENUM_CLASS_PATTERNS,
    RAW_ENUM_PATTERN,
    _build_effective_ingredient_text,
    _extract_top_tags,
    _parenthetical_depth,
    _subingredient_bracket_count,
)

# First-ingredient weight-ordered category patterns (multilingual packaging labels)
FIRST_INGR_WATER_RE = re.compile(r"^(?:water|eau|wasser|agua|acqua|aqua)\b", re.IGNORECASE)
FIRST_INGR_SUGAR_RE = re.compile(
    r"^(?:sugar|sucre|zucker|az[uú]car|zucchero|glucose|fructose|syrup|sirop|sirup|corn syrup|cane sugar)\b",
    re.IGNORECASE,
)
FIRST_INGR_FLOUR_RE = re.compile(
    r"^(?:wheat flour|flour|farine|mehl|harina|semolina|oat|rice|maize|corn)\b", re.IGNORECASE
)
FIRST_INGR_OIL_FAT_RE = re.compile(
    r"^(?:oil|huile|aceite|olio|palm|sunflower|rapeseed|olive oil|butter|beurre|cream|cr[eè]me)\b",
    re.IGNORECASE,
)
FIRST_INGR_MILK_DAIRY_RE = re.compile(
    r"^(?:milk|lait|milch|leche|latte|skimmed milk|whole milk|yogurt|cheese|whey)\b", re.IGNORECASE
)
FIRST_INGR_MEAT_FISH_RE = re.compile(
    r"^(?:pork|beef|chicken|turkey|salmon|tuna|fish|meat|poulet|porc|boeuf|b[oœ]uf|viande|fleisch)\b",
    re.IGNORECASE,
)
FIRST_INGR_VEG_FRUIT_RE = re.compile(
    r"^(?:tomato|tomatoes|tomate|apple|potato|onion|carrot|strawberry|orange|banana|fruit|pea)\b",
    re.IGNORECASE,
)
PCT_VALUE_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
NON_LATIN_CHAR_RE = re.compile(r"[^\x00-\x7f\u00c0-\u024f]")


class SparseTextFeatureBuilder(BaseEstimator, TransformerMixin):
    """Build combined Word (1,2) + Char_wb (3,5) sparse TF-IDF from raw effective packaging text.

    Strictly fits ONLY on training data. Captures E-numbers (e.g. e322) and non-Latin scripts.
    """

    def __init__(
        self,
        word_max_features: int = 50_000,
        char_max_features: int = 50_000,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        min_df_word: int = 3,
        min_df_char: int = 5,
        use_word: bool = True,
        use_char: bool = True,
        include_product_name_text: bool = False,
    ) -> None:
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.min_df_word = min_df_word
        self.min_df_char = min_df_char
        self.use_word = use_word
        self.use_char = use_char
        self.include_product_name_text = include_product_name_text

    def _prepare_text(self, df: pd.DataFrame) -> pd.Series:
        eff = _build_effective_ingredient_text(df).fillna("")
        if not self.include_product_name_text:
            return eff
        pname = df["product_name_clean"].fillna("") if "product_name_clean" in df.columns else pd.Series("", index=df.index)
        return (pname + " __sep__ " + eff).str.strip()

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SparseTextFeatureBuilder":
        texts = self._prepare_text(X)
        self.word_vec_ = None
        self.char_vec_ = None

        if self.use_word:
            # Unicode \w{2,} retains E-numbers (e322), numbers+units, and Cyrillic/Greek/Arabic/CJK tokens
            self.word_vec_ = TfidfVectorizer(
                max_features=self.word_max_features,
                ngram_range=self.word_ngram_range,
                min_df=self.min_df_word,
                max_df=0.95,
                stop_words=MULTILINGUAL_STOPWORDS,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w{2,}\b",
                dtype=np.float32,
            )
            self.word_vec_.fit(texts)

        if self.use_char:
            self.char_vec_ = TfidfVectorizer(
                analyzer="char_wb",
                max_features=self.char_max_features,
                ngram_range=self.char_ngram_range,
                min_df=self.min_df_char,
                max_df=0.95,
                sublinear_tf=True,
                dtype=np.float32,
            )
            self.char_vec_.fit(texts)

        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        texts = self._prepare_text(X)
        mats = []
        if self.word_vec_ is not None:
            mats.append(self.word_vec_.transform(texts))
        if self.char_vec_ is not None:
            mats.append(self.char_vec_.transform(texts))
        if len(mats) == 1:
            return mats[0].tocsr()
        return sparse.hstack(mats, format="csr", dtype=np.float32)


class EnhancedStructuredExtractor(BaseEstimator, TransformerMixin):
    """Enhanced Branch B tabular feature extractor with explicit provenance and missingness comparison.

    Improvements over Stage 4 PackagingFeatureExtractor:
      - Missingness flags for ALL 8 nutrition cols + sodium_100g, plus option for native NaN vs median fill
      - Conservative macro-consistency indicator (macro_sum > 105g, salt/sodium discrepancy)
      - Ingredient ordering features (1st ingredient weight-order category, 1st-3-ingredient additive cue)
      - Non-Latin script count/ratio & ingredient diversity metrics
      - Train-fitted TruncatedSVD semantic projections from effective ingredient text
      - Optional OFF additives_tags ('strict_packaging') or metadata ('extended_metadata')
    """

    def __init__(
        self,
        feature_mode: str = "raw_text_packaging",
        missing_strategy: str = "median_all_flags",
        svd_components: int = 48,
        seed: int = 2026,
    ) -> None:
        self.feature_mode = feature_mode
        self.missing_strategy = missing_strategy  # 'median_5_flags', 'median_all_flags', 'native_nan_all_flags'
        self.svd_components = svd_components
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> "EnhancedStructuredExtractor":
        df = X
        all_nutr = NUTRITION_BASE_COLS + ["sodium_100g"]
        self.nutr_medians_: dict[str, float] = {}
        for col in all_nutr:
            if col in df.columns:
                med = float(df[col].median())
                self.nutr_medians_[col] = 0.0 if np.isnan(med) else med
            else:
                self.nutr_medians_[col] = 0.0

        self.svd_tfidf_ = None
        self.svd_ = None
        if self.svd_components > 0:
            eff = _build_effective_ingredient_text(df).fillna("")
            dyn_min_df = min(10, max(1, len(df) // 500))
            self.svd_tfidf_ = TfidfVectorizer(
                max_features=20_000,
                ngram_range=(1, 2),
                min_df=dyn_min_df,
                stop_words=MULTILINGUAL_STOPWORDS,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w{2,}\b",
                dtype=np.float32,
            )
            X_tf = self.svd_tfidf_.fit_transform(eff)
            n_comp = min(self.svd_components, max(1, X_tf.shape[1] - 1))
            self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            self.svd_.fit(X_tf)

        self.top_additives_: list[str] = []
        self.top_categories_: list[str] = []
        self.top_countries_: list[str] = []
        self.top_labels_: list[str] = []
        self.top_langs_: list[str] = []
        self.brand_freq_: dict[str, float] = {}

        if self.feature_mode in ("strict_packaging", "packaging_plus_category", "extended_metadata"):
            self.top_additives_ = _extract_top_tags(df["additives_tags"], 30)
        if self.feature_mode in ("packaging_plus_category", "extended_metadata"):
            self.top_categories_ = _extract_top_tags(df["categories_tags"], 60, exclude_exact=EXCLUDED_CATEGORIES)
            self.top_countries_ = _extract_top_tags(df["countries_tags"], 20)
        if self.feature_mode == "extended_metadata":
            self.top_labels_ = _extract_top_tags(df["labels_tags"], 20, exclude_substrings=EXCLUDED_LABEL_SUBSTRINGS)
            self.top_langs_ = list(df["lang"].fillna("unknown").value_counts().head(10).index)
            n_docs = max(len(df), 1)
            bc = df["brands_clean"].fillna("").value_counts()
            self.brand_freq_ = {k: float(v / n_docs) for k, v in bc.items() if k != ""}

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X
        n = len(df)
        feat: dict[str, np.ndarray] = {}

        # 1. Nutrition features + missingness handling
        all_nutr = NUTRITION_BASE_COLS + ["sodium_100g"]
        flag_cols = (
            ["energy_kcal_100g", "saturated_fat_100g", "sugars_100g", "fiber_100g", "salt_100g"]
            if self.missing_strategy == "median_5_flags"
            else all_nutr
        )
        use_native_nan = self.missing_strategy == "native_nan_all_flags"

        feat["has_nutrition"] = df["has_nutrition"].to_numpy(dtype=np.float32)
        filled_vals: dict[str, np.ndarray] = {}
        for col in all_nutr:
            raw = df[col].to_numpy(dtype=np.float32) if col in df.columns else np.full(n, np.nan, dtype=np.float32)
            miss = np.isnan(raw).astype(np.float32)
            filled = np.where(miss == 1.0, self.nutr_medians_[col], raw).astype(np.float32)
            filled_vals[col] = filled
            feat[col] = raw if use_native_nan else filled
            if col in flag_cols:
                feat[f"{col}_missing"] = miss

        sugar = filled_vals["sugars_100g"]
        carb = filled_vals["carbohydrates_100g"]
        fat = filled_vals["fat_100g"]
        sat_fat = filled_vals["saturated_fat_100g"]
        prot = filled_vals["proteins_100g"]
        fiber = filled_vals["fiber_100g"]
        kcal = filled_vals["energy_kcal_100g"]
        salt = filled_vals["salt_100g"]
        sodium = filled_vals["sodium_100g"]

        feat["nutr_missing_count"] = np.sum(
            [np.isnan(df[c].to_numpy(dtype=np.float32)) for c in NUTRITION_BASE_COLS], axis=0
        ).astype(np.float32)
        feat["sugar_to_carb_ratio"] = np.clip(sugar / (carb + 1e-3), 0.0, 1.5).astype(np.float32)
        feat["sat_fat_to_fat_ratio"] = np.clip(sat_fat / (fat + 1e-3), 0.0, 1.5).astype(np.float32)
        feat["fiber_to_carb_ratio"] = np.clip(fiber / (carb + 1e-3), 0.0, 1.5).astype(np.float32)
        feat["prot_to_fat_ratio"] = np.clip(prot / (fat + 1e-3), 0.0, 20.0).astype(np.float32)
        feat["macro_sum_100g"] = (fat + carb + prot).astype(np.float32)
        feat["macro_sum_gt_105_flag"] = (feat["macro_sum_100g"] > 105.0).astype(np.float32)
        feat["salt_sodium_diff"] = np.abs(salt - sodium * 2.5).astype(np.float32)
        feat["macro_kcal_est"] = (fat * 9.0 + carb * 4.0 + prot * 4.0).astype(np.float32)
        feat["kcal_discrepancy"] = (kcal - feat["macro_kcal_est"]).astype(np.float32)
        feat["zero_kcal_flag"] = (kcal == 0.0).astype(np.float32)
        feat["high_sugar_flag"] = (sugar >= 15.0).astype(np.float32)
        feat["high_salt_flag"] = (salt >= 1.5).astype(np.float32)

        pure_fat = ((fat >= 90.0) & (sugar <= 2.0) & (prot <= 2.0)).astype(np.float32)
        pure_sugar = ((sugar >= 90.0) & (fat <= 2.0) & (prot <= 2.0)).astype(np.float32)
        pure_salt = (salt >= 80.0).astype(np.float32)
        pure_starch = ((carb >= 70.0) & (sugar <= 5.0) & (fat <= 3.0) & (prot <= 15.0)).astype(np.float32)
        feat["culinary_single_macro_fat"] = pure_fat
        feat["culinary_single_macro_sugar"] = pure_sugar
        feat["culinary_single_macro_salt"] = pure_salt
        feat["culinary_single_macro_starch"] = pure_starch
        feat["is_pure_culinary_profile"] = np.maximum.reduce([pure_fat, pure_sugar, pure_salt, pure_starch])
        feat["high_sugar_low_fiber"] = ((sugar >= 15.0) & (fiber <= 1.5)).astype(np.float32)

        # 2. Raw-text additive cues & synonyms
        eff = _build_effective_ingredient_text(df).fillna("")
        has_ing = df["has_ingredients_text"].to_numpy(dtype=np.float32)
        unique_enums = eff.map(lambda s: float(len(set(RAW_ENUM_PATTERN.findall(s)))) if s else 0.0).to_numpy(dtype=np.float32)
        feat["raw_enum_unique_count"] = unique_enums
        feat["raw_enum_count"] = eff.str.count(RAW_ENUM_PATTERN).to_numpy(dtype=np.float32)
        for cls_name, pattern in RAW_ENUM_CLASS_PATTERNS.items():
            feat[cls_name] = eff.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

        cue_sum = (unique_enums > 0).astype(np.float32)
        for kw_name in (
            "kw_flavouring",
            "kw_emulsifier_lecithin",
            "kw_stabilizer_thickener",
            "kw_modified_starch",
            "kw_sweetener",
            "kw_preservative",
            "kw_colour",
        ):
            cue_sum = cue_sum + eff.str.contains(INGREDIENT_KEYWORD_PATTERNS[kw_name], regex=True).to_numpy(dtype=np.float32)
        feat["raw_additive_cue_count"] = cue_sum.astype(np.float32)

        syn_counts = np.zeros(n, dtype=np.float32)
        syn_unique = np.zeros(n, dtype=np.float32)
        for syn_name, pattern in RAW_ADDITIVE_SYNONYM_PATTERNS.items():
            matched = eff.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)
            feat[syn_name] = matched
            syn_counts += matched
            syn_unique += (matched > 0).astype(np.float32)
        feat["syn_additive_total_count"] = syn_counts
        feat["syn_additive_unique_classes"] = syn_unique
        feat["has_ultra_processing_marker"] = (
            (feat["syn_sweeteners"] > 0)
            | (feat["syn_industrial_sugars_syrups"] > 0)
            | (feat["syn_industrial_fats_oils"] > 0)
            | (feat["syn_modified_starches"] > 0)
            | (feat["syn_emulsifiers_surfactants"] > 0)
        ).astype(np.float32)
        feat["raw_additives_none_detected"] = (
            (has_ing == 1.0) & (unique_enums == 0.0) & (cue_sum == 0.0) & (syn_counts == 0.0)
        ).astype(np.float32)

        # 3. Ingredient complexity, ordering, diversity, non-Latin indicators
        word_lists = eff.str.split()
        word_counts = word_lists.str.len().fillna(0).to_numpy(dtype=np.float32)
        unique_word_counts = word_lists.map(lambda ws: float(len(set(ws))) if isinstance(ws, list) else 0.0).to_numpy(dtype=np.float32)
        text_lens = eff.str.len().to_numpy(dtype=np.float32)
        comma_counts = np.where(has_ing == 1.0, eff.str.count(",") + 1, 0).astype(np.float32)
        parenthetical_depth = eff.map(_parenthetical_depth).to_numpy(dtype=np.float32)
        subingr_brackets = eff.map(_subingredient_bracket_count).to_numpy(dtype=np.float32)

        # Ingredient ordering: first segment & first-3 comma segments
        first_ingr = eff.str.split(",", n=1).str[0].fillna("").str.strip()
        first3_ingr = eff.map(lambda s: ", ".join(s.split(",")[:3]) if s else "")

        feat["has_ingredients_text"] = has_ing
        feat["ingredient_text_len"] = text_lens
        feat["ingredient_comma_count"] = comma_counts
        feat["ingredient_word_count"] = word_counts
        feat["ingredient_unique_word_count"] = unique_word_counts
        feat["ingredient_diversity_ratio"] = np.where(word_counts > 0, unique_word_counts / np.maximum(word_counts, 1.0), 0.0).astype(np.float32)
        feat["avg_ingredient_word_len"] = np.where(word_counts > 0, text_lens / np.maximum(word_counts, 1.0), 0.0).astype(np.float32)
        feat["has_parentheses_subingredients"] = eff.str.contains(r"\(", regex=True).to_numpy(dtype=np.float32)
        feat["has_percentage_listed"] = eff.str.contains(r"%", regex=True).to_numpy(dtype=np.float32)
        feat["percentage_declaration_count"] = eff.str.count(PCT_VALUE_RE).to_numpy(dtype=np.float32)
        feat["ingredient_parenthetical_depth"] = parenthetical_depth
        feat["subingredient_bracket_count"] = subingr_brackets
        feat["subingredient_bracket_ratio"] = (subingr_brackets / np.maximum(comma_counts, 1.0)).astype(np.float32)

        # Non-Latin coverage
        non_latin_cnt = eff.map(lambda s: float(len(NON_LATIN_CHAR_RE.findall(s))) if s else 0.0).to_numpy(dtype=np.float32)
        feat["has_non_latin_script"] = (non_latin_cnt > 0).astype(np.float32)
        feat["non_latin_char_ratio"] = np.where(text_lens > 0, non_latin_cnt / np.maximum(text_lens, 1.0), 0.0).astype(np.float32)

        # First-ingredient weight-order cues
        feat["first_ingr_is_water"] = first_ingr.str.contains(FIRST_INGR_WATER_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first_ingr_is_sugar"] = first_ingr.str.contains(FIRST_INGR_SUGAR_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first_ingr_is_flour"] = first_ingr.str.contains(FIRST_INGR_FLOUR_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first_ingr_is_oil_fat"] = first_ingr.str.contains(FIRST_INGR_OIL_FAT_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first_ingr_is_milk"] = first_ingr.str.contains(FIRST_INGR_MILK_DAIRY_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first_ingr_is_meat_fish"] = first_ingr.str.contains(FIRST_INGR_MEAT_FISH_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first_ingr_is_veg_fruit"] = first_ingr.str.contains(FIRST_INGR_VEG_FRUIT_RE, regex=True).to_numpy(dtype=np.float32)
        feat["first3_has_sugar_syrup"] = first3_ingr.str.contains(INGREDIENT_KEYWORD_PATTERNS["kw_sugar_syrup"], regex=True).to_numpy(dtype=np.float32)
        feat["first3_has_refined_oil"] = first3_ingr.str.contains(INGREDIENT_KEYWORD_PATTERNS["kw_refined_oil_fat"], regex=True).to_numpy(dtype=np.float32)
        feat["first3_has_salt"] = first3_ingr.str.contains(INGREDIENT_KEYWORD_PATTERNS["kw_salt"], regex=True).to_numpy(dtype=np.float32)

        # Single-ingredient / short culinary fallback
        pname = df["product_name_clean"].fillna("") if "product_name_clean" in df.columns else pd.Series("", index=df.index)
        gname = df["generic_name_clean"].fillna("") if "generic_name_clean" in df.columns else pd.Series("", index=df.index)
        feat["culinary_keyword_in_product_text"] = (
            (has_ing == 0.0) & (pname.str.contains(CULINARY_KEYWORD_PATTERN, regex=True) | gname.str.contains(CULINARY_KEYWORD_PATTERN, regex=True))
        ).to_numpy(dtype=np.float32)
        feat["is_single_or_two_ingredient"] = ((has_ing == 1.0) & (comma_counts <= 2.0) & (cue_sum == 0.0) & (syn_counts == 0.0)).astype(np.float32)

        for kw_name, pattern in INGREDIENT_KEYWORD_PATTERNS.items():
            feat[kw_name] = eff.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

        feat["flavour_x_thickener"] = (feat["kw_flavouring"] * feat["kw_stabilizer_thickener"]).astype(np.float32)
        feat["modified_starch_x_flavour"] = (feat["kw_modified_starch"] * feat["kw_flavouring"]).astype(np.float32)
        feat["fat_x_emulsifier"] = (fat * feat["kw_emulsifier_lecithin"]).astype(np.float32)
        feat["additives_to_ingredient_ratio"] = (
            (feat["raw_enum_count"] + feat["kw_flavouring"] + feat["kw_modified_starch"]) / np.maximum(comma_counts, 1.0)
        ).astype(np.float32)

        blocks = [pd.DataFrame(feat, index=df.index)]

        # 4. TruncatedSVD semantic projections (fit on train only)
        if self.svd_ is not None and self.svd_tfidf_ is not None:
            svd_mat = self.svd_.transform(self.svd_tfidf_.transform(eff)).astype(np.float32)
            svd_cols = [f"ingr_svd_{i}" for i in range(svd_mat.shape[1])]
            blocks.append(pd.DataFrame(svd_mat, columns=svd_cols, index=df.index))

        # 5. Optional OFF-parsed additives (strict_packaging+)
        if self.top_additives_:
            add_dict: dict[str, np.ndarray] = {
                "additives_tag_count": df["additives_tag_count"].to_numpy(dtype=np.float32),
                "additives_known_zero": df["additives_known_zero"].to_numpy(dtype=np.float32),
            }
            add_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["additives_tags"]]
            for tag in self.top_additives_:
                add_dict[f"add__{tag.replace(':', '_')}"] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in add_sets), dtype=np.float32, count=n
                )
            blocks.append(pd.DataFrame(add_dict, index=df.index))

        # 6. Optional categories & countries (packaging_plus_category+)
        if self.top_categories_:
            cat_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["categories_tags"]]
            cat_dict: dict[str, np.ndarray] = {
                "has_categories": df["has_categories"].to_numpy(dtype=np.float32),
                "n_categories": np.fromiter((float(len(s)) for s in cat_sets), dtype=np.float32, count=n),
            }
            for tag in self.top_categories_:
                cat_dict[f"cat__{tag.replace(':', '_').replace('-', '_')}"] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in cat_sets), dtype=np.float32, count=n
                )
            blocks.append(pd.DataFrame(cat_dict, index=df.index))

        if self.top_countries_:
            ctry_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["countries_tags"]]
            ctry_dict: dict[str, np.ndarray] = {
                "has_countries": df["has_countries"].to_numpy(dtype=np.float32),
                "n_countries": np.fromiter((float(len(s)) for s in ctry_sets), dtype=np.float32, count=n),
            }
            for tag in self.top_countries_:
                ctry_dict[f"country__{tag.replace(':', '_').replace('-', '_')}"] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in ctry_sets), dtype=np.float32, count=n
                )
            blocks.append(pd.DataFrame(ctry_dict, index=df.index))

        # 7. Optional extended metadata
        if self.feature_mode == "extended_metadata":
            lbl_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["labels_tags"]]
            langs = df["lang"].fillna("unknown")
            meta_dict: dict[str, np.ndarray] = {
                "has_brands": df["has_brands"].to_numpy(dtype=np.float32),
                "brand_freq": df["brands_clean"].map(lambda b: self.brand_freq_.get(b, 0.0)).to_numpy(dtype=np.float32),
                "has_product_name": df["has_product_name"].to_numpy(dtype=np.float32),
                "product_name_len": pname.str.len().to_numpy(dtype=np.float32),
                "n_labels": np.fromiter((float(len(s)) for s in lbl_sets), dtype=np.float32, count=n),
            }
            for tag in self.top_labels_:
                meta_dict[f"label__{tag.replace(':', '_').replace('-', '_')}"] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in lbl_sets), dtype=np.float32, count=n
                )
            for lc in self.top_langs_:
                meta_dict[f"lang__{lc}"] = (langs == lc).to_numpy(dtype=np.float32)
            blocks.append(pd.DataFrame(meta_dict, index=df.index))

        out_df = pd.concat(blocks, axis=1).astype(np.float32)
        self.feature_names_out_ = list(out_df.columns)
        return out_df.to_numpy(dtype=np.float32)


def optimize_class_multipliers(
    y_true: np.ndarray,
    proba: np.ndarray,
    bounds: tuple[float, float] = (0.65, 1.65),
) -> np.ndarray:
    """Constrained optimization of per-class probability multipliers w[k] to maximize Macro F1.

    Uses coordinate search followed by bounded Nelder-Mead on [w1, w2, w3, 1.0].
    """
    best_w = np.ones(4, dtype=float)
    best_f1 = float(f1_score(y_true, proba.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))

    # Coordinate refinement (2 passes)
    grid = np.linspace(bounds[0], bounds[1], 41)
    for _ in range(2):
        for k in range(3):  # fix w[3] = 1.0 for scale invariance
            cur_best_val = best_w[k]
            for val in grid:
                cand = best_w.copy()
                cand[k] = val
                preds = (proba * cand[None, :]).argmax(axis=1) + 1
                sc = float(f1_score(y_true, preds, labels=NOVA_CLASSES, average="macro", zero_division=0))
                if sc > best_f1:
                    best_f1 = sc
                    cur_best_val = val
            best_w[k] = cur_best_val

    def _neg_f1(w3: np.ndarray) -> float:
        w3_c = np.clip(w3, bounds[0], bounds[1])
        w = np.array([w3_c[0], w3_c[1], w3_c[2], 1.0])
        preds = (proba * w[None, :]).argmax(axis=1) + 1
        return -float(f1_score(y_true, preds, labels=NOVA_CLASSES, average="macro", zero_division=0))

    res = minimize(_neg_f1, best_w[:3], method="Nelder-Mead", options={"maxiter": 250})
    w_opt = np.array([*np.clip(res.x, bounds[0], bounds[1]), 1.0])
    cand_f1 = float(f1_score(y_true, (proba * w_opt[None, :]).argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))
    return w_opt if cand_f1 > best_f1 else best_w


def apply_class_multipliers(proba: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (proba * weights[None, :]).argmax(axis=1) + 1


# --- category/country tag bag for the text branch (used by run_v2_200k.py --text-tags and the demo app) ---

def _tag_tokens(row_cats: Any, row_ctry: Any) -> list[str]:
    toks: list[str] = []
    if isinstance(row_cats, (list, np.ndarray)):
        toks.extend(f"cat={t}" for t in row_cats if t not in EXCLUDED_CATEGORIES)
    if isinstance(row_ctry, (list, np.ndarray)):
        toks.extend(f"ctry={t}" for t in row_ctry)
    return toks


def _identity(x: list[str]) -> list[str]:
    return x


class TextPlusTagsBuilder:
    """Ingredient word+char TF-IDF (SparseTextFeatureBuilder) + an L2-normalised bag of ALL
    OFF category & country tags. Fitted on training rows only."""

    def __init__(self, **b_kw: Any) -> None:
        self.text = SparseTextFeatureBuilder(**b_kw)
        self.tags = TfidfVectorizer(analyzer=_identity, min_df=5, max_features=20_000, sublinear_tf=True, dtype=np.float32)

    @staticmethod
    def _docs(df: pd.DataFrame) -> list[list[str]]:
        return [_tag_tokens(c, k) for c, k in zip(df["categories_tags"], df["countries_tags"])]

    def fit(self, df: pd.DataFrame) -> "TextPlusTagsBuilder":
        self.text.fit(df)
        self.tags.fit(self._docs(df))
        return self

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.hstack([self.text.transform(df), self.tags.transform(self._docs(df))], format="csr", dtype=np.float32)
