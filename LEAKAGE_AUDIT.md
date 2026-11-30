# TARGET LEAKAGE & PROVENANCE AUDIT

**Audit Date:** 2026-11-30  
**Companion Inventory:** [`FEATURE_PROVENANCE.csv`](FEATURE_PROVENANCE.csv) (all `111` raw columns in `data/raw/food.parquet`)

---

## 1. Prohibited / Oracle Columns Excluded Everywhere
The following raw OFF columns directly encode or mirror the target, post-hoc database scores, or OFF's internal ingredient parser output and are **strictly banned** from every feature regime:

| Prohibited Column Group | Why Excluded | Enforcement Stage |
|---|---|---|
| `nova_group`, `nova_groups`, `nova_groups_tags` | Direct target / exact target tag copies | Dropped at Stage 1 (`nova_groups*`) or held solely as label `y` |
| `nutriscore_grade`, `nutriscore_score`, `environmental_score_*`, `food_groups_tags`, `nutrient_levels_tags` | Downstream / rule-coupled nutrition & processing scores (`en:nutriscore` correlates directly with NOVA) | Excluded at Stage 1 DuckDB query (`labels_tags` also strips any tag containing `nutriscore`, `ecoscore`, `environmental`, `nova`) |
| `with_sweeteners`, `with_non_nutritive_sweeteners`, `known_ingredients_n`, `unknown_ingredients_n`, `ingredients_from_palm_oil_n`, `ingredients_analysis_tags`, `ingredients_without_ciqual_codes*`, `ciqual_food_name_tags`, `new_additives_n` | Derived from OFF's centralised ingredient taxonomy parser — the exact engine that assigns NOVA labels | Dropped at Stage 1 or Stage 3 (`oracle_columns_dropped`); verified absent by `test_no_target_or_oracle_columns_in_features` |
| `popularity_key`, `scans_n`, `unique_scans_n`, `completeness`, `data_quality_*`, `states_tags`, `misc_tags`, `editors`, `rev` | Database curation / scan popularity proxies | Excluded at Stage 1/3 |
| HTML `<span>` / `class="allergen"` markup | Web formatting artefact inside contributor text | Stripped by `normalize_text()` at Stage 3; verified by `test_html_stripping_removes_markup` |

---

## 2. Explicit Feature Configuration Boundaries
| Regime | Nutrition (Printed) | Raw `ingredients_text` + Raw Regexes | OFF `additives_tags` | Clean `categories` & `countries` | `name` / `brand` / `lang` / filtered `labels` | Target-Leakage Status |
|---|---|---|---|---|---|---|
| **A. `raw_text_packaging` (Primary Honest)** | Yes | Yes | **No** | **No** | Fallback name only when ingredients missing | **Zero parser circularity** — strictest packaging-only benchmark |
| **B. `strict_packaging`** | Yes | Yes | **Yes** | **No** | Fallback name only | Uses OFF's additive tag parser (`~1–2%` F1 uplift over raw regex) — explicitly disclosed |
| **C. `packaging_plus_category`** | Yes | Yes | Yes | **Yes** | Fallback name only | Partial OFF category circularity (`categories_tags` helps unlabelled NOVA 1/2) — reported separately |
| **D. `extended_metadata`** | Yes | Yes | Yes | Yes | **Yes** | Upper-bound metadata setting (brand/region priors) — reported separately |

Additional isolated source configurations for Phase 9 Ablation:
- **E. Nutrition-only** (`nutrition`)
- **F. Ingredients-only** (`ingredients`)
- **G. Raw-text additives-only** (`raw_text_additives`) / **OFF-parsed additives-only** (`additives`)

---

## 3. Preprocessing & Split Leakage Safeguards
1. **Training-Only Fit Discipline:** `PackagingFeatureExtractor.fit()`, `TfidfVectorizer.fit()`, `StandardScaler.fit()`, `TruncatedSVD.fit()`, `PCA.fit()`, `Cleanlab` OOF noise filtering, and out-of-fold meta-learner features are fitted **strictly on training data** (or inside each CV fold), never on `val` or `test`. Verified by `test_extractor_fits_only_on_train_and_matches_dimensions`.
2. **Group-Disjoint Splits:** `10-fold StratifiedGroupKFold` on `split_group_id` ensures **0 shared barcodes**, **0 shared groups**, and **0 shared `ingr_skeleton >= 20`** across train/val/test (`test_zero_group_barcode_and_near_duplicate_overlap_across_splits`).
3. **Previously Inspected Test Set Disclosure:** Because `test_bench` (`20,000` rows) and `test_full` (`215,450` rows) were evaluated in Round 2 and Stage 5b prior to this audit, they are disclosed as **previously inspected test partitions**, not virgin lockbox sets. Accordingly, **100% of new hyperparameter tuning, feature choices, blend weights, and class threshold multipliers are selected strictly on `val_bench` / `val_full`** without peeking at `test_bench` / `test_full` until the final freeze.
