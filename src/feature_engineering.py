"""Stage 4 (Second-Round Audited): Provenance-explicit PackagingFeatureExtractor with raw_text_packaging mode."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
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
]

NUTRITION_MISSING_FLAG_COLS = [
    "energy_kcal_100g",
    "saturated_fat_100g",
    "sugars_100g",
    "fiber_100g",
    "salt_100g",
]

MULTILINGUAL_STOPWORDS = [
    "and", "or", "of", "in", "with", "from", "the", "for", "to", "as", "by", "on", "may", "contain", "contains", "less", "than",
    "de", "du", "des", "la", "le", "les", "et", "en", "au", "aux", "avec", "sans", "ou", "pour", "par", "dans", "peut", "contenir",
    "und", "mit", "aus", "von", "der", "die", "das", "den", "im", "kann", "spuren", "enthalten",
    "con", "sin", "el", "los", "las", "del", "por", "para", "di", "da", "il", "lo", "gli", "per", "puo", "contenere", "met", "zonder",
    "span", "class", "allergen", "quot", "amp", "nbsp",
]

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

# Raw-text E-number patterns (extracted directly from package ingredients_text, without OFF additives_tags)
RAW_ENUM_CLASS_PATTERNS = {
    "raw_enum_colour": re.compile(r"\be\s?1[0-8]\d[a-z]?\b"),
    "raw_enum_preservative": re.compile(r"\be\s?2\d{2}[a-z]?\b"),
    "raw_enum_antioxidant": re.compile(r"\be\s?3\d{2}[a-z]?\b"),
    "raw_enum_emulsifier": re.compile(r"\be\s?(?:322|43[2-6]|47[1-9]|48[1-3]|49[1-5])[a-z]?\b"),
    "raw_enum_thickener": re.compile(r"\be\s?(?:40\d|41\d|42[0-5]|44\d|46\d|14\d{2})[a-z]?\b"),
    "raw_enum_raising_phosphate": re.compile(r"\be\s?(?:339|34[01]|45[0-2]|50[0-3])[a-z]?\b"),
    "raw_enum_enhancer": re.compile(r"\be\s?6[2-5]\d[a-z]?\b"),
    "raw_enum_sweetener": re.compile(r"\be\s?(?:42[01]|95\d|96\d)[a-z]?\b"),
}

# Spelled-out additive and ultra-processing marker regexes printed directly on product packages
RAW_ADDITIVE_SYNONYM_PATTERNS = {
    "syn_sweeteners": re.compile(
        r"\b(?:aspartam[a-z]*|acesulfam[a-z]*|sucralos[a-z]*|saccharin[a-z]*|steviol[a-z]*|stevia|neotam[a-z]*|advantam[a-z]*|cyclamat[a-z]*|isomalt[a-z]*|maltitol[a-z]*|sorbitol[a-z]*|xylitol[a-z]*|erythritol[a-z]*)\b",
        re.IGNORECASE,
    ),
    "syn_emulsifiers_surfactants": re.compile(
        r"\b(?:lecithin[a-z]*|l[eé]cithine[a-z]*|polysorbat[a-z]*|mono.{0,10}diglycerid[a-z]*|polyglycerol[a-z]*|stearoyl.{0,5}lactylate|ammonium phosphatid[a-z]*|datem)\b",
        re.IGNORECASE,
    ),
    "syn_thickeners_gums": re.compile(
        r"\b(?:carrageen[a-z]*|xanthan[a-z]*|guar gum|gellan[a-z]*|locust bean gum|carob gum|acacia gum|gum arabic|carboxymethylcellulose|cellulose gum|hydroxypropyl methylcellulose|sodium alginate|agar-?agar|konjac)\b",
        re.IGNORECASE,
    ),
    "syn_preservatives": re.compile(
        r"\b(?:sodium benzoate|potassium sorbate|calcium propionate|sodium nitrite|potassium nitrate|metabisulfite|sorbic acid|benzoic acid|nisin|natamycin|sulfite|sulphite)\b",
        re.IGNORECASE,
    ),
    "syn_antioxidants_acids": re.compile(
        r"\b(?:ascorbic acid|sodium ascorbate|ascorbyl palmitate|tocopherol[a-z]*|tbhq|butylated hydroxy|propyl gallate|erythorbic acid)\b",
        re.IGNORECASE,
    ),
    "syn_flavour_enhancers": re.compile(
        r"\b(?:monosodium glutamate|glutamate|disodium inosinate|disodium guanylate|ribonucleotide[a-z]*|yeast extract|extrait de levure|hefeextrakt|hydrolyzed vegetable protein|hydrolyzed protein)\b",
        re.IGNORECASE,
    ),
    "syn_modified_starches": re.compile(
        r"\b(?:modified starch|amidon modifi[a-z]*|modifizierte st[aä]rke|almid[oó]n modificad[a-z]*|dextrin[a-z]*|maltodextrin[a-z]*|acetylated distarch|hydroxypropyl distarch)\b",
        re.IGNORECASE,
    ),
    "syn_industrial_sugars_syrups": re.compile(
        r"\b(?:high fructose|glucose-fructose|isoglucose|invert sugar|sucre inverti|invertzucker|corn syrup solid[a-z]*|sirop de glucose|glucosesirup|jarabe de glucosa)\b",
        re.IGNORECASE,
    ),
    "syn_industrial_fats_oils": re.compile(
        r"\b(?:partially hydrogenated|partiellement hydrog[eé]n[eé][a-z]*|interesterified|interest[eé]rifi[eé][a-z]*|fractionated palm|palm stearin|graisse hydrog[eé]n[eé]e|geh[aä]rtetes fett)\b",
        re.IGNORECASE,
    ),
    "syn_flavours_colours": re.compile(
        r"\b(?:artificial flavou?r[a-z]*|ar[oô]me artificiel[a-z]*|smoke flavou?r[a-z]*|ar[oô]me de fum[eé]e|nature-identical|titanium dioxide|dioxyde de titane|allura red|tartrazine|sunset yellow|brilliant blue)\b",
        re.IGNORECASE,
    ),
}

# Culinary ingredient keywords printed on package for single-ingredient foods
CULINARY_KEYWORD_PATTERN = re.compile(
    r"\b(?:oil|oils|huile|huiles|aceite|olio|ol|sugar|sucre|azucar|zucker|zucchero|salt|sel|sal|salz|sale|butter|beurre|mantequilla|burro|flour|farine|harina|mehl|farina|vinegar|vinaigre|vinagre|essig|aceto|honey|miel|honig|miele|starch|amidon|fecule|almidon|starke|lard|saindoux|manteca)\b",
    re.IGNORECASE,
)

def _parenthetical_depth(text: str) -> float:
    """Compute maximum nesting depth of parentheses in raw ingredient text."""
    if not text:
        return 0.0
    cur = max_d = 0
    for ch in text:
        if ch in "([":
            cur += 1
            if cur > max_d:
                max_d = cur
        elif ch in ")]":
            if cur > 0:
                cur -= 1
    return float(max_d)

def _subingredient_bracket_count(text: str) -> float:
    """Count sub-ingredient parenthetical or bracketed groupings."""
    if not text:
        return 0.0
    return float(len(re.findall(r"\([^)]+\)", text)) + len(re.findall(r"\[[^\]]+\]", text)))

def _build_effective_ingredient_text(df: pd.DataFrame) -> pd.Series:
    """Build effective ingredient text, using generic/product name for single-ingredient items without a dedicated list."""
    ing = df["ingredients_text_clean"].fillna("") if "ingredients_text_clean" in df.columns else pd.Series("", index=df.index)
    missing = (ing == "") | (ing.str.len() < 3)
    if not missing.any():
        return ing

    gen = df["generic_name_clean"].fillna("") if "generic_name_clean" in df.columns else pd.Series("", index=df.index)
    pname = df["product_name_clean"].fillna("") if "product_name_clean" in df.columns else pd.Series("", index=df.index)

    # Use generic name first, then product name if generic is missing
    fallback = np.where(gen != "", gen, pname)
    effective = ing.copy()
    effective.loc[missing] = pd.Series(fallback, index=df.index).loc[missing]
    return effective

INGREDIENT_KEYWORD_PATTERNS = {
    "kw_sugar_syrup": re.compile(
        r"\b(?:sugar|sugars|sucre|sucres|zucker|azucar|azúcar|zucchero|suiker|sucrose|fructose|glucose|dextrose|syrup|sirop|sirup|jarabe|maltodextrin|maltodextrine)\b"
    ),
    "kw_salt": re.compile(r"\b(?:salt|sel|salz|sal|sale|zout)\b"),
    "kw_refined_oil_fat": re.compile(
        r"\b(?:oil|oils|huile|huiles|öl|ol|aceite|olio|olie|palm|palme|sunflower|tournesol|sonnenblumen|rapeseed|colza|raps|hydrogenated|hydrogénée|hydrogenee|margarine)\b"
    ),
    "kw_flavouring": re.compile(r"(?:flavour|flavor|arôme|arome|aromes|aroma|aromen|aromastoff|sabor|aromat)"),
    "kw_emulsifier_lecithin": re.compile(r"(?:emulsif|émulsif|emulgator|lecithin|lécithine|lecithine|diglycerid|mono-?\s*and\s*diglycerid)"),
    "kw_stabilizer_thickener": re.compile(
        r"(?:stabilis|stabiliz|thicken|épaississ|epaississ|verdick|xanthan|guar|carrageen|pectin|pectine|gelatin|gelatine)"
    ),
    "kw_modified_starch": re.compile(r"(?:modified.*starch|amidon modifi|modifizierte.*stärke|modifizierte.*starke|almid[oó]n modificad)"),
    "kw_sweetener": re.compile(r"(?:sweetener|édulcorant|edulcorant|süßstoff|sussstoff|edulcorante|aspartam|sucralos|acesulfam|steviol)"),
    "kw_preservative": re.compile(r"(?:preservativ|conservat|konservier|sorbat|benzoat|nitrit|sulfite|sulphite)"),
    "kw_protein_isolate": re.compile(
        r"(?:protein isolate|whey|lactosérum|lactoserum|casein|gluten|hydrolys|hydrolyz|soy protein|milk powder|lait en poudre|milchpulver)"
    ),
    "kw_colour": re.compile(r"(?:colour|colorant|farbstoff|colorante)"),
    "kw_organic_bio": re.compile(r"\b(?:organic|biologique|bio|ökologisch|okologisch|ecologico)\b"),
}

RAW_ENUM_PATTERN = re.compile(r"\be\s?[1-9]\d{2,3}[a-z]?\b")

EXCLUDED_LABEL_SUBSTRINGS = ("nutriscore", "ecoscore", "environmental", "nova")
EXCLUDED_CATEGORIES = {"en:undefined"}

GROUP_PROVENANCE = {
    "nutrition": "raw_printed_nutrition_facts",
    "ingredients": "raw_printed_ingredients_text",
    "raw_text_additives": "raw_text_additive_regex_rules",
    "additives": "off_parsed_additives_tags",
    "categories": "off_taxonomy_categories_tags",
    "countries": "off_packaging_countries_tags",
    "metadata": "extended_product_metadata",
}


def _extract_top_tags(
    series: pd.Series,
    top_k: int,
    exclude_exact: set[str] | None = None,
    exclude_substrings: tuple[str, ...] = (),
) -> list[str]:
    counter: Counter[str] = Counter()
    excl = exclude_exact or set()
    for tags in series:
        if isinstance(tags, (list, np.ndarray)):
            for t in tags:
                if t in excl:
                    continue
                tl = str(t).lower()
                if any(sub in tl for sub in exclude_substrings):
                    continue
                counter[t] += 1
    return [tag for tag, _ in counter.most_common(top_k)]


class PackagingFeatureExtractor(BaseEstimator, TransformerMixin):
    """Leakage-free scikit-learn transformer with explicit provenance separation.

    feature_mode:
      - 'raw_text_packaging': nutrition + HTML-cleaned raw ingredients + raw-text additive rules (NO OFF parser tags).
      - 'strict_packaging': nutrition + HTML-cleaned raw ingredients + OFF-parsed additives_tags.
      - 'packaging_plus_category': strict_packaging + clean categories & countries.
      - 'extended_metadata': adds product name, brand frequency, language, and non-nutriscore labels.
    """

    def __init__(
        self,
        feature_mode: str = "raw_text_packaging",
        active_groups: tuple[str, ...] | None = None,
        top_additives_k: int = 25,
        top_categories_k: int = 60,
        top_countries_k: int = 20,
        top_labels_k: int = 20,
        top_langs_k: int = 10,
        ingr_tfidf_max_features: int = 200,
        name_tfidf_max_features: int = 30,
        as_dataframe: bool = False,
    ) -> None:
        self.feature_mode = feature_mode
        self.active_groups = active_groups
        self.top_additives_k = top_additives_k
        self.top_categories_k = top_categories_k
        self.top_countries_k = top_countries_k
        self.top_labels_k = top_labels_k
        self.top_langs_k = top_langs_k
        self.ingr_tfidf_max_features = ingr_tfidf_max_features
        self.name_tfidf_max_features = name_tfidf_max_features
        self.as_dataframe = as_dataframe

    def _resolved_groups(self) -> tuple[str, ...]:
        if self.active_groups is not None:
            return self.active_groups
        if self.feature_mode == "raw_text_packaging":
            return ("nutrition", "ingredients", "raw_text_additives")
        if self.feature_mode == "strict_packaging":
            return ("nutrition", "additives", "ingredients")
        if self.feature_mode == "packaging_plus_category":
            return ("nutrition", "additives", "ingredients", "categories", "countries")
        if self.feature_mode == "extended_metadata":
            return ("nutrition", "additives", "ingredients", "categories", "countries", "metadata")
        raise ValueError(f"Unknown feature_mode: {self.feature_mode}")

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PackagingFeatureExtractor":
        """Fit all medians, vocabularies, and TF-IDF models strictly on training fold X."""
        df = X
        self.nutr_medians_: dict[str, float] = {}
        for col in NUTRITION_BASE_COLS:
            med = float(df[col].median())
            self.nutr_medians_[col] = 0.0 if np.isnan(med) else med

        n_docs = max(len(df), 1)
        active = set(self._resolved_groups())
        dyn_min_df = min(15, max(1, n_docs // 200))

        self.top_additives_ = _extract_top_tags(df["additives_tags"], self.top_additives_k) if "additives" in active else []
        self.top_categories_ = (
            _extract_top_tags(df["categories_tags"], self.top_categories_k, exclude_exact=EXCLUDED_CATEGORIES)
            if "categories" in active
            else []
        )
        self.top_countries_ = _extract_top_tags(df["countries_tags"], self.top_countries_k) if "countries" in active else []
        self.top_labels_ = (
            _extract_top_tags(df["labels_tags"], self.top_labels_k, exclude_substrings=EXCLUDED_LABEL_SUBSTRINGS)
            if "metadata" in active
            else []
        )

        lang_counts = df["lang"].fillna("unknown").value_counts()
        self.top_langs_ = list(lang_counts.head(self.top_langs_k).index) if "metadata" in active else []

        brand_counts = df["brands_clean"].fillna("").value_counts() if "metadata" in active else pd.Series(dtype=int)
        self.brand_freq_ = {k: float(v / n_docs) for k, v in brand_counts.items() if k != ""}

        self.ingr_tfidf_ = None
        if "ingredients" in active:
            effective_ing = _build_effective_ingredient_text(df)
            self.ingr_tfidf_ = TfidfVectorizer(
                max_features=self.ingr_tfidf_max_features,
                ngram_range=(1, 2),
                min_df=dyn_min_df,
                stop_words=MULTILINGUAL_STOPWORDS,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b",
                dtype=np.float32,
            )
            self.ingr_tfidf_.fit(effective_ing)

        self.name_tfidf_ = None
        if "metadata" in active:
            self.name_tfidf_ = TfidfVectorizer(
                max_features=self.name_tfidf_max_features,
                ngram_range=(1, 1),
                min_df=dyn_min_df,
                stop_words=MULTILINGUAL_STOPWORDS,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b",
                dtype=np.float32,
            )
            self.name_tfidf_.fit(df["product_name_clean"].fillna(""))

        self.feature_groups_: dict[str, list[str]] = {}
        self.feature_names_out_: list[str] = []
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Transform raw split DataFrame into leak-free float32 features."""
        df = X
        active = set(self._resolved_groups())
        groups: dict[str, list[str]] = {}
        blocks: list[pd.DataFrame] = []

        # 1. Nutrition features (raw printed nutrition panel)
        if "nutrition" in active:
            nutr_dict: dict[str, np.ndarray] = {}
            nutr_dict["has_nutrition"] = df["has_nutrition"].to_numpy(dtype=np.float32)
            for col in NUTRITION_BASE_COLS:
                raw = df[col].to_numpy(dtype=np.float32)
                miss = np.isnan(raw).astype(np.float32)
                filled = np.where(miss == 1.0, self.nutr_medians_[col], raw).astype(np.float32)
                nutr_dict[col] = filled
                if col in NUTRITION_MISSING_FLAG_COLS:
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

            # Culinary single-macro profiles (distinguishes NOVA 2: fats/oils, sugars, salts, starches)
            pure_fat = ((fat >= 90.0) & (sugar <= 2.0) & (prot <= 2.0)).astype(np.float32)
            pure_sugar = ((sugar >= 90.0) & (fat <= 2.0) & (prot <= 2.0)).astype(np.float32)
            pure_salt = (salt >= 80.0).astype(np.float32)
            pure_starch = ((carb >= 70.0) & (sugar <= 5.0) & (fat <= 3.0) & (prot <= 15.0)).astype(np.float32)
            nutr_dict["culinary_single_macro_fat"] = pure_fat
            nutr_dict["culinary_single_macro_sugar"] = pure_sugar
            nutr_dict["culinary_single_macro_salt"] = pure_salt
            nutr_dict["culinary_single_macro_starch"] = pure_starch
            nutr_dict["is_pure_culinary_profile"] = np.maximum.reduce([pure_fat, pure_sugar, pure_salt, pure_starch])
            nutr_dict["high_sugar_low_fiber"] = ((sugar >= 15.0) & (nutr_dict.get("fiber_100g", np.zeros_like(sugar)) <= 1.5)).astype(np.float32)

            nutr_df = pd.DataFrame(nutr_dict, index=df.index)
            groups["nutrition"] = list(nutr_df.columns)
            blocks.append(nutr_df)

        # 2a. Raw-text additive rules (extracted strictly from ingredients_text_clean, NO OFF additives_tags)
        if "raw_text_additives" in active:
            effective_ing = _build_effective_ingredient_text(df)
            has_ing = df["has_ingredients_text"].to_numpy(dtype=np.float32)
            raw_add_dict: dict[str, np.ndarray] = {}

            unique_enums = effective_ing.map(lambda s: float(len(set(RAW_ENUM_PATTERN.findall(s)))) if s else 0.0).to_numpy(
                dtype=np.float32
            )
            raw_add_dict["raw_enum_unique_count"] = unique_enums
            for cls_name, pattern in RAW_ENUM_CLASS_PATTERNS.items():
                raw_add_dict[cls_name] = effective_ing.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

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
                cue_sum = cue_sum + effective_ing.str.contains(INGREDIENT_KEYWORD_PATTERNS[kw_name], regex=True).to_numpy(
                    dtype=np.float32
                )
            raw_add_dict["raw_additive_cue_count"] = cue_sum.astype(np.float32)

            # Spelled-out additive synonym indicators
            syn_counts = np.zeros(len(df), dtype=np.float32)
            syn_unique_classes = np.zeros(len(df), dtype=np.float32)
            for syn_name, pattern in RAW_ADDITIVE_SYNONYM_PATTERNS.items():
                matched = effective_ing.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)
                raw_add_dict[syn_name] = matched
                syn_counts += matched
                syn_unique_classes += (matched > 0).astype(np.float32)
            raw_add_dict["syn_additive_total_count"] = syn_counts
            raw_add_dict["syn_additive_unique_classes"] = syn_unique_classes
            raw_add_dict["has_ultra_processing_marker"] = (
                (raw_add_dict.get("syn_sweeteners", np.zeros(len(df))) > 0)
                | (raw_add_dict.get("syn_industrial_sugars_syrups", np.zeros(len(df))) > 0)
                | (raw_add_dict.get("syn_industrial_fats_oils", np.zeros(len(df))) > 0)
                | (raw_add_dict.get("syn_modified_starches", np.zeros(len(df))) > 0)
                | (raw_add_dict.get("syn_emulsifiers_surfactants", np.zeros(len(df))) > 0)
            ).astype(np.float32)

            raw_add_dict["raw_additives_none_detected"] = (
                (has_ing == 1.0) & (unique_enums == 0.0) & (cue_sum == 0.0) & (syn_counts == 0.0)
            ).astype(np.float32)

            raw_add_df = pd.DataFrame(raw_add_dict, index=df.index)
            groups["raw_text_additives"] = list(raw_add_df.columns)
            blocks.append(raw_add_df)

        # 2b. OFF-parsed additive tags (provenance: Open Food Facts taxonomy parser)
        if "additives" in active:
            add_dict: dict[str, np.ndarray] = {
                "additives_tag_count": df["additives_tag_count"].to_numpy(dtype=np.float32),
                "additives_known_zero": df["additives_known_zero"].to_numpy(dtype=np.float32),
            }
            add_joined = df["additives_tags"].apply(
                lambda x: " ".join(x) if isinstance(x, (list, np.ndarray)) else ""
            )
            for cls_name, pattern in ADDITIVE_CLASS_PATTERNS.items():
                add_dict[cls_name] = add_joined.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

            add_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["additives_tags"]]
            for tag in self.top_additives_:
                col_name = f"add__{tag.replace(':', '_')}"
                add_dict[col_name] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in add_sets), dtype=np.float32, count=len(df)
                )

            add_df = pd.DataFrame(add_dict, index=df.index)
            groups["additives"] = list(add_df.columns)
            blocks.append(add_df)

        # 3. Ingredient features (purely from HTML-stripped raw package text)
        if "ingredients" in active:
            effective_ing = _build_effective_ingredient_text(df)
            has_ing = df["has_ingredients_text"].to_numpy(dtype=np.float32)
            word_counts = effective_ing.str.split().str.len().fillna(0).to_numpy(dtype=np.float32)
            text_lens = effective_ing.str.len().to_numpy(dtype=np.float32)
            comma_counts = np.where(has_ing == 1.0, effective_ing.str.count(",") + 1, 0).astype(np.float32)

            parenthetical_depth = effective_ing.map(_parenthetical_depth).to_numpy(dtype=np.float32)
            subingr_bracket_count = effective_ing.map(_subingredient_bracket_count).to_numpy(dtype=np.float32)

            pname = df["product_name_clean"].fillna("") if "product_name_clean" in df.columns else pd.Series("", index=df.index)
            gname = df["generic_name_clean"].fillna("") if "generic_name_clean" in df.columns else pd.Series("", index=df.index)
            culinary_text_match = (
                (has_ing == 0.0)
                & (
                    pname.str.contains(CULINARY_KEYWORD_PATTERN, regex=True)
                    | gname.str.contains(CULINARY_KEYWORD_PATTERN, regex=True)
                )
            ).to_numpy(dtype=np.float32)

            ing_dict: dict[str, np.ndarray] = {
                "has_ingredients_text": has_ing,
                "ingredient_text_len": text_lens,
                "ingredient_comma_count": comma_counts,
                "ingredient_word_count": word_counts,
                "avg_ingredient_word_len": np.where(
                    word_counts > 0, text_lens / np.maximum(word_counts, 1.0), 0.0
                ).astype(np.float32),
                "has_parentheses_subingredients": effective_ing.str.contains(r"\(", regex=True).to_numpy(dtype=np.float32),
                "has_percentage_listed": effective_ing.str.contains(r"%", regex=True).to_numpy(dtype=np.float32),
                "raw_enum_count": effective_ing.str.count(RAW_ENUM_PATTERN).to_numpy(dtype=np.float32),
                "ingredient_parenthetical_depth": parenthetical_depth,
                "subingredient_bracket_count": subingr_bracket_count,
                "subingredient_bracket_ratio": (subingr_bracket_count / np.maximum(comma_counts, 1.0)).astype(np.float32),
                "culinary_keyword_in_product_text": culinary_text_match,
            }
            for kw_name, pattern in INGREDIENT_KEYWORD_PATTERNS.items():
                ing_dict[kw_name] = effective_ing.str.contains(pattern, regex=True).to_numpy(dtype=np.float32)

            # Feature interactions
            flavour = ing_dict["kw_flavouring"]
            thickener = ing_dict["kw_stabilizer_thickener"]
            mod_starch = ing_dict["kw_modified_starch"]
            emulsifier = ing_dict["kw_emulsifier_lecithin"]
            fat_val = df["fat_100g"].fillna(0.0).to_numpy(dtype=np.float32)

            ing_dict["flavour_x_thickener"] = (flavour * thickener).astype(np.float32)
            ing_dict["modified_starch_x_flavour"] = (mod_starch * flavour).astype(np.float32)
            ing_dict["fat_x_emulsifier"] = (fat_val * emulsifier).astype(np.float32)
            ing_dict["additives_to_ingredient_ratio"] = (
                (ing_dict["raw_enum_count"] + ing_dict["kw_flavouring"] + ing_dict["kw_modified_starch"])
                / np.maximum(comma_counts, 1.0)
            ).astype(np.float32)

            ing_eng_df = pd.DataFrame(ing_dict, index=df.index)

            assert self.ingr_tfidf_ is not None
            ingr_mat = self.ingr_tfidf_.transform(effective_ing).toarray().astype(np.float32)
            ingr_cols = [
                f"tfidf_ingr__{tok.replace(' ', '_')}"
                for tok in self.ingr_tfidf_.get_feature_names_out()
            ]
            ingr_tfidf_df = pd.DataFrame(ingr_mat, columns=ingr_cols, index=df.index)

            ing_full_df = pd.concat([ing_eng_df, ingr_tfidf_df], axis=1)
            groups["ingredients"] = list(ing_full_df.columns)
            blocks.append(ing_full_df)

        # 4. Categories
        if "categories" in active:
            cat_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["categories_tags"]]
            cat_dict: dict[str, np.ndarray] = {
                "has_categories": df["has_categories"].to_numpy(dtype=np.float32),
                "n_categories": np.fromiter((float(len(s)) for s in cat_sets), dtype=np.float32, count=len(df)),
            }
            for tag in self.top_categories_:
                col_name = f"cat__{tag.replace(':', '_').replace('-', '_')}"
                cat_dict[col_name] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in cat_sets), dtype=np.float32, count=len(df)
                )

            cat_df = pd.DataFrame(cat_dict, index=df.index)
            groups["categories"] = list(cat_df.columns)
            blocks.append(cat_df)

        # 5. Countries
        if "countries" in active:
            country_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["countries_tags"]]
            ctry_dict: dict[str, np.ndarray] = {
                "has_countries": df["has_countries"].to_numpy(dtype=np.float32),
                "n_countries": np.fromiter((float(len(s)) for s in country_sets), dtype=np.float32, count=len(df)),
            }
            for tag in self.top_countries_:
                col_name = f"country__{tag.replace(':', '_').replace('-', '_')}"
                ctry_dict[col_name] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in country_sets), dtype=np.float32, count=len(df)
                )
            ctry_df = pd.DataFrame(ctry_dict, index=df.index)
            groups["countries"] = list(ctry_df.columns)
            blocks.append(ctry_df)

        # 6. Extended Metadata
        if "metadata" in active:
            label_sets = [set(x) if isinstance(x, (list, np.ndarray)) else set() for x in df["labels_tags"]]
            langs = df["lang"].fillna("unknown")
            meta_dict: dict[str, np.ndarray] = {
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
            for tag in self.top_labels_:
                col_name = f"label__{tag.replace(':', '_').replace('-', '_')}"
                meta_dict[col_name] = np.fromiter(
                    (1.0 if tag in s else 0.0 for s in label_sets), dtype=np.float32, count=len(df)
                )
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

        out_df = pd.concat(blocks, axis=1).astype(np.float32)
        out_df.columns = pd.Index(
            [f"{c}_{i}" if list(out_df.columns).count(c) > 1 else c for i, c in enumerate(out_df.columns)]
        )
        self.feature_groups_ = groups
        self.feature_names_out_ = list(out_df.columns)

        if self.as_dataframe:
            return out_df
        return out_df.to_numpy(dtype=np.float32)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)


def build_benchmark_features(
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Fit extractors on train_bench ONLY for all 4 provenance regimes and export feature provenance table."""
    train_df = pd.read_parquet(processed_dir / "train_bench.parquet")
    val_df = pd.read_parquet(processed_dir / "val_bench.parquet")
    test_df = pd.read_parquet(processed_dir / "test_bench.parquet")

    summary: dict[str, Any] = {
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "modes": {},
    }

    provenance_rows: list[dict[str, str]] = []
    for mode in ("raw_text_packaging", "strict_packaging", "packaging_plus_category", "extended_metadata"):
        ext = PackagingFeatureExtractor(feature_mode=mode, as_dataframe=True)
        ext.fit(train_df)
        X_tr = ext.transform(train_df)
        X_va = ext.transform(val_df)
        X_te = ext.transform(test_df)

        if mode == "raw_text_packaging":
            X_tr.to_parquet(processed_dir / "X_train_raw_text.parquet", index=False)
            X_va.to_parquet(processed_dir / "X_val_raw_text.parquet", index=False)
            X_te.to_parquet(processed_dir / "X_test_raw_text.parquet", index=False)
            joblib.dump(ext, processed_dir / "feature_extractor_raw_text.joblib")
            with open(processed_dir / "feature_groups_raw_text.json", "w", encoding="utf-8") as f:
                json.dump(ext.feature_groups_, f, indent=2)
        elif mode == "strict_packaging":
            X_tr.to_parquet(processed_dir / "X_train_strict.parquet", index=False)
            X_va.to_parquet(processed_dir / "X_val_strict.parquet", index=False)
            X_te.to_parquet(processed_dir / "X_test_strict.parquet", index=False)
            joblib.dump(ext, processed_dir / "feature_extractor_strict.joblib")
            with open(processed_dir / "feature_groups_strict.json", "w", encoding="utf-8") as f:
                json.dump(ext.feature_groups_, f, indent=2)
        elif mode == "extended_metadata":
            X_tr.to_parquet(processed_dir / "X_train_bench.parquet", index=False)
            X_va.to_parquet(processed_dir / "X_val_bench.parquet", index=False)
            X_te.to_parquet(processed_dir / "X_test_bench.parquet", index=False)
            joblib.dump(ext, processed_dir / "feature_extractor.joblib")
            with open(processed_dir / "feature_groups.json", "w", encoding="utf-8") as f:
                json.dump(ext.feature_groups_, f, indent=2)

        for grp_name, cols in ext.feature_groups_.items():
            for col in cols:
                provenance_rows.append(
                    {
                        "feature_mode": mode,
                        "feature_group": grp_name,
                        "feature_name": col,
                        "provenance": GROUP_PROVENANCE.get(grp_name, "unknown"),
                    }
                )

        summary["modes"][mode] = {
            "n_features": int(X_tr.shape[1]),
            "group_counts": {g: len(cols) for g, cols in ext.feature_groups_.items()},
        }

    pd.DataFrame(provenance_rows).to_csv(processed_dir / "feature_provenance.csv", index=False)
    Path("results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(provenance_rows).to_csv(Path("results/feature_provenance.csv"), index=False)
    np.save(processed_dir / "y_train_bench.npy", train_df["nova_group"].to_numpy(dtype=np.int64))
    np.save(processed_dir / "y_val_bench.npy", val_df["nova_group"].to_numpy(dtype=np.int64))
    np.save(processed_dir / "y_test_bench.npy", test_df["nova_group"].to_numpy(dtype=np.int64))

    with open(processed_dir / "stage4_feature_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
