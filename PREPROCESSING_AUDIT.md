# PREPROCESSING AUDIT — Open Food Facts NOVA Classification

**Dataset:** Open Food Facts (`openfoodfacts/product-database`, `food.parquet`)  
**Download Date:** 2026-11-28 | **File Size:** `7,716,177,869` bytes (`7.72 GB`) | **License:** Open Database License (ODbL)  
**Raw Rows:** `4,807,583` (`111` columns) | **Valid NOVA (1–4) Rows:** `1,120,043` (`23.30%`)

---

## 1. Dataset Suitability & Label Quality Limitations
- **Why Open Food Facts fits:** It is the largest public packaged-food database with product-level NOVA labels (`1,120,043` labeled products across >100 languages), raw printed `ingredients_text`, and per-100g nutrition tables.
- **How NOVA labels are generated:** Open Food Facts NOVA labels (`1–4`) are **crowdsourced and partly rule-derived** by Open Food Facts' taxonomy engine from contributor-entered ingredient text, additive markers, and category tags (plus occasional manual curator overrides).
- **Scientific Distinction:** High accuracy on this task measures **how well our models recover the Open Food Facts database's NOVA labels from packaging fields**, NOT independent clinical/dietetic validation of food processing. Cleanlab Confident Learning independently flagged **2.58% (`1,803` of `70,000`)** training rows as likely mislabelled or contradictory.

---

## 2. Missing Value Audit (Distinguishing Absent vs Missing vs Zero)
From `eda_summary.json` (`1,120,043` valid NOVA rows) and `DATASET_STATISTICS.json` (`1,077,249` clean rows):
- **Empty/Missing `ingredients_text`:** `4.74%` overall, **structurally concentrated in NOVA 2 (`70.98%` missing!)** and NOVA 1 (`4.91%` missing) vs `0.00%` in NOVA 3 and NOVA 4. Why? Many single-ingredient culinary oils/sugars/salts (`NOVA 2`) or fresh produce (`NOVA 1`) have no multi-item ingredient list on pack, so contributors leave `ingredients_text` blank and rely on `product_name`/`generic_name`.
- **Truly Absent vs Missing Additives:**
  - `additives_known_zero`: `has_ingredients_text == 1` AND zero additives detected -> truly additive-free product.
  - `additives_unknown`: `has_ingredients_text == 0` -> cannot tell if additives exist because ingredient text was never entered.
  - Raw-text analogue: `raw_additives_none_detected` distinguishes `has_ingredients_text == 1` with zero E-numbers/synonyms/cues from missing ingredient text.
- **Zero Nutrition vs Missing Nutrition:**
  - `21,518` clean products have `energy_kcal_100g == 0` and `17,158` have all macronutrients `== 0` (legitimate water, tea, coffee, vinegar, salt, diet drinks).
  - Missing nutrients (`10.73%` `energy_kcal_100g`, `12.99%` `sugars_100g`, `32.41%` `fiber_100g`) are **never blindly zero-filled**. Instead, `PackagingFeatureExtractor` fits **training-split medians** inside `fit()` and pairs them with explicit `_missing` binary indicator columns. (We experimentally compare median+flags vs native `NaN` handling for GBDTs in `run_v2_experiments.py`).

---

## 3. Nutritional Data Cleaning Audit
In `src/preprocessing.py` (`clean_and_split`):
- **Range bounds (`[0, 100]` per 100g, `[0, 900]` kcal/100g):** Set physically impossible values to `NaN` rather than discarding entire products (`10,803` energy rows, `9,900` carbs, `4,796` sugars, `4,078` fat, `901` protein, `803` salt, `560` sodium, `513` sat_fat, `292` fiber). Note: `energy-kcal` was extracted directly from OFF's `nutriments` struct (`name = 'energy-kcal'`), avoiding direct mixing with `energy-kj`, though `>900` kcal entries often reflect kJ mistakenly logged in the kcal field.
- **Consistency rules (with `0.5g` rounding tolerance):**
  - `sugars_100g > carbohydrates_100g + 0.5`: `1,515` rows set to `NaN`.
  - `saturated_fat_100g > fat_100g + 0.5`: `913` rows set to `NaN`.
  - `salt_100g` missing while `sodium_100g` present: imputed as `min(sodium_100g * 2.5, 100)`.
- **Additional anomalies discovered in Phase 1 Audit (`DATASET_STATISTICS.json`):**
  - `salt_sodium_inconsistent_gt_1g` (`|salt - 2.5*sodium| > 1.0`): `2,848` rows (`0.26%`).
  - `macro_sum_gt_105g` (`fat + carbs + protein > 105g`): `3,566` rows (`0.33%`) — retained conservatively with `NaN`/model tolerance rather than destructive row deletion, and measured in validation experiments.

---

## 4. Ingredient Text Preprocessing & Skeleton Audit
- **HTML Stripping (`normalize_text`):** Uses `html.unescape()` and `<[^>]+>` removal. Previously, raw `<span class="allergen">` tags leaked into TF-IDF (`tfidf_ingr__span`, `class_allergen`). Verified clean by `test_html_stripping_removes_markup`.
- **Two Bugs Discovered in Current Feature Extraction & Skeleton Normalization:**
  1. **TF-IDF Token Pattern Drops E-numbers & Non-Latin Scripts:** `PackagingFeatureExtractor.ingr_tfidf_` currently uses `token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b"` and `max_features=200`. That **strips out E-numbers (`e322`, `e471`, present in `100,142` rows!) and all non-Latin scripts (`48,879` rows in Russian, Bulgarian, Greek, Arabic, Japanese, etc.)**, and omits character n-grams! Fixing this in our new Branch A sparse text pipeline (`token_pattern=r"(?u)\b\w{2,}\b"` + `char_wb (3,5)`) unlocks substantial legitimate signal.
  2. **Non-Latin Skeleton Limitation (`build_ingredient_skeleton`):** `NON_ALPHA_RE = re.compile(r"[^a-zà-ÿ\s]+")` strips non-Latin scripts to empty strings on `7,998` ingredient-bearing rows, falling back to `name+brand` grouping. **Observed impact check:** we verified `0` shared non-Latin `>=20`-char `ingredients_text_clean` strings between `train_bench` and `test_bench`, so the benchmark split integrity holds cleanly.

---

## 5. Duplicate Detection & Group-Aware Splitting
- **Barcode deduplication:** `1,120,043` -> `1,120,022` (removed `21` exact barcode duplicates, keeping the row with highest non-null completeness).
- **Contradictory clone quarantine:** `3,002` rows sharing identical `(product_name_clean, ingredients_text_clean)` with conflicting `nova_group` labels were removed before splitting (not based on model errors).
- **Consistent clone deduplication:** `39,771` exact `(name, ingredients, nova_group)` duplicates removed -> `1,077,249` unique clean products across `937,604` `split_group_id` groups (Strategy 3: near-duplicate ingredient skeleton `>=20` chars else `name+brand` else `name` else `code`).
- **Cross-split leakage check (`train` / `val` / `test`):**
  - Shared `code`: **0** (both full `1.08M` and `100k` bench).
  - Shared `split_group_id`: **0** (both full and bench).
  - Shared `ingr_skeleton >= 20`: **0** (both full and bench).
  - Exact `ingredients_text_clean` sharing (`3.77%` in full / `446` rows in bench test): exclusively short `<20`-char single-ingredient commodity strings such as `"honig"`, `"honey"`, `"eggs"`, `"milk"`, `"poulet"`, `"miel"`, `"apples"`.
