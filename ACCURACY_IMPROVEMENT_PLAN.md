# Accuracy Improvement Plan — NOVA Food Classification

**Date:** 2026-11-28  
**Author:** Senior ML Engineer — Scientific Review  
**Repository:** https://github.com/Moksha2709/NOVA-project

---

## 1. Why Accuracy Dropped — This Is Correct, Not a Bug

The drop from pre-audit ≈0.9518 Macro F1 to the corrected raw-text ≈0.894 Macro F1 is **scientifically expected and represents the true signal** in the data once leakage is removed.

| Version | LightGBM Accuracy | Macro F1 | Root Cause |
|---|---|---|---|
| Pre-Audit Original (leaked, 80/20 split) | 0.9588 | 0.9518 | HTML span tags, OFF additives parser flags, `en:nutriscore` in labels_tags, brands/names in features, pre-split TF-IDF fitting |
| Corrected Strict Packaging (195 feats, 70/10/20) | 0.9384 | 0.9113 | Leakage removed; group-aware split; fold-wise CV TF-IDF |
| Corrected Packaging + Category (279 feats) | 0.9544 | 0.9463 | Same methods + clean OFF category tags |
| Corrected Extended Metadata (345 feats) | 0.9540 | 0.9456 | Clean extended metadata, still no leakage |
| **Raw Text Packaging only (171 feats)** | **0.9261** | **0.8943** | No OFF parser output at all — purest packaging signal |

**Specific leaks that inflated the original score:**
1. `with_sweeteners` / `with_non_nutritive_sweeteners` — 99%+ predictive of NOVA 4; derived from OFF internal sugar taxonomy, not visible on the product package directly.
2. `known_ingredients_ratio` — #3 feature by importance (8440 Gini points); computed by the OFF database ingredient parser against its own taxonomy.
3. `tfidf_ingr__span`, `class_allergen`, `tfidf_ingr__class_bold` — TF-IDF on HTML markup tags that are annotation artefacts, not ingredient text.
4. `en:nutriscore` in `labels_tags` — Directly Pearson-correlated with NOVA groups (Nutri-Score is computed partly from the NOVA group itself).
5. Pre-split TF-IDF fitting — TF-IDF vocabulary was learned on the entire dataset before the train/test split, allowing statistical leakage of rare token statistics.

**The ~3% F1 gap between raw_text (0.894) and strict (0.911) comes from `additives_tags`**: The OFF additives parser scans raw ingredient text and builds a confirmed E-number taxonomy. This is real additive information but it is OFF database-derived (not simply reading off the printed code), which is a provenance distinction.

---

## 2. The Information-Theoretic Ceiling

Before optimising, understand **what is achievable** with packaging-only signals:

```
Raw packaging text → Feature extraction → NOVA classification

Available signal:
  ✓ Nutrient values (sugar g, fat g, saturates g, salt g, proteins g, energy kcal)
  ✓ Ingredient list text (raw, multilingual, noisy)
  ✓ Ingredient count (from commas in raw text)
  ✓ Additive cues (E-number regex patterns in text, additive name synonyms)
  ✓ Processing-indicator keyword counts (preservative, flavour, modified starch, etc.)
  ✓ Product category (if using packaging_plus_category regime)

Missing signal (without OFF parser):
  ✗ Confirmed E-number taxonomy membership
  ✗ Ingredient synonym resolution (e.g. "Lecithin" = E322)
  ✗ Brand processing history
  ✗ Nutri-Score (leaked proxy)
```

The theoretical upper bound for packaging-only text classification of NOVA groups is estimated at **~0.92–0.95 Macro F1** given the ambiguity inherent in NOVA 1 vs NOVA 2 and NOVA 3 vs NOVA 4 boundary cases. The current corrected model already achieves 0.894 with raw text alone, and 0.946 when clean category information is added.

---

## 3. Legitimate Improvement Plan (No Leakage)

The following improvements are scientifically valid, implementable, and do not re-introduce any previously removed leakage.

### A. Feature Engineering Improvements

#### A1. Richer Additive Synonym Dictionary (Highest Impact — Estimated +1.5% F1)

**Problem:** The current raw-text additive detector uses 8 E-number class regexes. Actual food labels often use common names instead of E-numbers ("aspartame" instead of E951).

**Implementation in `src/feature_engineering.py`:**

```python
# Add to RAW_ADDITIVE_SYNONYMS list
ADDITIVE_SYNONYMS = [
    # Sweeteners (NOVA 4 indicator)
    r"\baspartame\b", r"\bacesulfame\b", r"\bsucralose\b", r"\bsaccharin\b",
    r"\bstevia\b", r"\bneotame\b", r"\badvantame\b",
    # Emulsifiers
    r"\blecithin\b", r"\bpolysorbate\b", r"\bsoy lecithin\b", r"\bsunflower lecithin\b",
    r"\bmono.{0,10}diglyceride", r"\bcarrageenan\b", r"\bguar gum\b",
    r"\bxanthan gum\b", r"\bgellan gum\b", r"\bcarboxymethylcellulose\b",
    # Preservatives
    r"\bsodium benzoate\b", r"\bpotassium sorbate\b", r"\bsorbate\b",
    r"\bbenzoate\b", r"\bnitrite\b", r"\bnitrate\b", r"\bsodium nitrite\b",
    # Colours / flavourings
    r"\bartificial color", r"\bartificial colour", r"\bnatural flavor", r"\bnatural flavour",
    r"\bartificial flavor", r"\bartificial flavour",
    # Starch modifiers
    r"\bmodified starch\b", r"\bmodified corn starch\b", r"\bmodified food starch\b",
    r"\bhydroxypropyl\b", r"\bacetylated\b", r"\boxidized starch\b",
    # Fats (processing indicators)
    r"\bpartially hydrogenated\b", r"\binteresterified\b", r"\bhigh.{0,5}fructose\b",
    r"\bcorn syrup solid", r"\bmaltodextrin\b", r"\bdextrose\b",
    r"\bhydrolyzed\b", r"\bhydrolysed\b",
]

# Count how many synonyms appear in the raw text
feat["additive_synonym_count"] = sum(
    bool(re.search(pat, text_lower)) for pat in ADDITIVE_SYNONYMS
)
```

**Why valid:** These are names printed on food packages. No OFF parser required.

---

#### A2. N-gram Bigram Expansion for TF-IDF (Estimated +0.5% F1)

**Problem:** The current TF-IDF uses `ngram_range=(1,1)` (unigrams only). Key NOVA signals are multi-word phrases: "corn syrup", "palm oil", "natural flavor", "partially hydrogenated".

**Implementation:**

```python
# In PackagingFeatureExtractor._build_tfidf_pipeline()
TfidfVectorizer(
    ngram_range=(1, 2),     # Add bigrams
    max_features=400,        # Increase from 200 to accommodate bigrams
    min_df=15,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode",
    analyzer="word",
)
```

**Why valid:** Bigrams are extracted purely from the printed ingredient text.

---

#### A3. Ingredient Complexity Features (Estimated +0.3% F1)

**Problem:** NOVA 4 products tend to have deeply nested sub-ingredients in parentheses. This structural complexity is not currently captured.

**Implementation:**

```python
def _parenthetical_depth(text: str) -> int:
    """Maximum nesting depth of parenthetical sub-ingredient lists."""
    max_depth = depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth = max(0, depth - 1)
    return max_depth

def _subingredient_count(text: str) -> int:
    """Count sub-ingredient groups (content inside parentheses)."""
    return len(re.findall(r"\([^)]+\)", text))

feat["ingredient_parenthetical_depth"] = _parenthetical_depth(text_lower)
feat["ingredient_subgroup_count"] = _subingredient_count(text_lower)
feat["ingredient_bracket_ratio"] = feat["ingredient_subgroup_count"] / max(1, feat["ingredient_comma_count"])
```

---

#### A4. Interaction Features (Estimated +0.3% F1)

**Problem:** The relationship between additive count and ingredient list length is non-linear and highly predictive of NOVA 4.

**Implementation:**

```python
# After computing base features
feat["additives_per_ingredient"] = feat["additive_synonym_count"] / max(1, feat["ingredient_comma_count"])
feat["sweetener_x_nutrition_sugar"] = feat["kw_sweetener"] * min(feat.get("sugars_100g", 0) or 0, 10)
feat["flavouring_x_modified_starch"] = feat["kw_flavouring"] * feat["kw_modified_starch"]
feat["high_sugar_low_fibre"] = int(
    (feat.get("sugars_100g", 0) or 0) > 15 and (feat.get("fiber_100g", 0) or 0) < 2
)
```

---

#### A5. Missing Ingredient Text Recovery (Estimated +0.4% F1)

**Problem:** 70.98% of NOVA 2 products lack `ingredients_text`. NOVA 2 products (culinary ingredients: olive oil, flour, salt) often have minimal ingredient lists or none on the package. Currently these have empty TF-IDF rows.

**Implementation in `src/preprocessing.py`:**

```python
# Use generic_name_clean as fallback for missing ingredients_text
# (generic name describes what the product is, e.g. "extra virgin olive oil")
df["ingredients_text_clean"] = df["ingredients_text_clean"].fillna("")
df["_has_ingredients"] = df["ingredients_text_clean"].str.len() > 10

# For products with generic_name but no ingredients, prepend it
mask = (~df["_has_ingredients"]) & (df["generic_name"].notna())
df.loc[mask, "ingredients_text_clean"] = (
    "[GENERIC] " + df.loc[mask, "generic_name"].str[:300]
)
```

**Why valid:** `generic_name` is the product's self-declared description; it is printed on the label.

---

### B. Model Improvements

#### B1. LightGBM Hyperparameter Search Expansion (Estimated +0.4% F1)

**Problem:** The current hyperparameter search uses only 3 candidates with limited parameter ranges.

**Implementation in `src/models.py`:**

```python
LGBM_PARAM_GRID = {
    "num_leaves": [63, 127, 255],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [300, 500, 800],
    "min_child_samples": [20, 50, 100],
    "reg_alpha": [0.0, 0.1, 0.5],
    "reg_lambda": [0.0, 0.1, 1.0],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

# Use RandomizedSearchCV with n_iter=20, cv=StratifiedGroupKFold(3)
# Select best config using validation Macro F1 (not test!)
```

**Why valid:** Standard hyperparameter search within training/validation data only.

---

#### B2. Soft-Voting Ensemble of Feature Regimes (Estimated +0.8% Macro F1)

**Problem:** Raw text, strict packaging, and packaging+category each capture different signal. Ensemble can recover complementary information.

**Implementation in `src/models.py`:**

```python
def build_ensemble_predictions(val_preds_dict: dict, val_labels: np.ndarray) -> np.ndarray:
    """
    Combine probability predictions from multiple feature regimes.
    Weights learned on validation set using Dirichlet search (no test leakage).
    """
    from scipy.optimize import minimize

    regimes = list(val_preds_dict.keys())
    stacked = np.stack([val_preds_dict[r] for r in regimes], axis=-1)  # (n, 4, k)

    def neg_macro_f1(weights):
        w = np.abs(weights) / np.abs(weights).sum()
        combined = (stacked * w).sum(axis=-1)
        preds = combined.argmax(axis=1) + 1
        return -f1_score(val_labels, preds, average="macro")

    result = minimize(neg_macro_f1, x0=np.ones(len(regimes)) / len(regimes), method="Nelder-Mead")
    optimal_weights = np.abs(result.x) / np.abs(result.x).sum()
    return optimal_weights  # Apply to test predictions
```

**Why valid:** Weights are fit on validation data, never on test data.

---

#### B3. Class-Weight Tuning for Minority Classes (Estimated +0.3% Macro F1)

**Problem:** NOVA 2 (smallest class, ~1,141 test samples) has the lowest F1 across all models (~0.90–0.93). Class weighting can improve minority-class recall.

**Implementation:**

```python
# In LightGBM/XGBoost: use class_weight or scale_pos_weight per class
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight("balanced", classes=np.array([1, 2, 3, 4]), y=y_train)
class_weight_dict = dict(enumerate(cw, start=1))

LGBMClassifier(
    class_weight=class_weight_dict,
    # ... other params
)
```

---

#### B4. Stacking Meta-Learner (Estimated +0.5% Macro F1)

**Problem:** A simple meta-learner can learn which base model is most reliable for each class.

**Implementation:**

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

stacker = StackingClassifier(
    estimators=[
        ("lgbm_raw", lgbm_raw_pipe),
        ("lgbm_strict", lgbm_strict_pipe),
        ("lgbm_cat", lgbm_cat_pipe),
    ],
    final_estimator=LogisticRegression(max_iter=1000, C=0.5),
    cv=StratifiedGroupKFold(n_splits=3),  # Uses training data only
    stack_method="predict_proba",
)
# Fit on training partition, evaluate on validation, report on test
```

---

### C. Data Improvements

#### C1. Semi-Supervised Pseudo-Labeling (Estimated +0.5–1.0% F1)

**Problem:** 3.69M products in the OFF dataset lack NOVA labels. High-confidence predictions can generate soft training signal.

**Implementation in `src/data_loader.py`:**

```python
def add_pseudo_labels(
    df_labeled: pd.DataFrame,
    df_unlabeled: pd.DataFrame,
    best_model,
    confidence_threshold: float = 0.98,
) -> pd.DataFrame:
    """
    Add high-confidence pseudo-labeled products to training data.
    Only products where P(predicted_class) >= threshold are included.
    """
    probs = best_model.predict_proba(df_unlabeled)
    max_probs = probs.max(axis=1)
    high_conf_mask = max_probs >= confidence_threshold

    pseudo_df = df_unlabeled[high_conf_mask].copy()
    pseudo_df["nova_group"] = probs[high_conf_mask].argmax(axis=1) + 1
    pseudo_df["sample_weight"] = max_probs[high_conf_mask]  # Confidence-weighted

    return pd.concat([df_labeled, pseudo_df], ignore_index=True)
```

**Why valid:** Pseudo-labels come from model predictions, not ground truth. Using confidence weighting reduces noise. This is a standard semi-supervised learning approach.

**Caveat:** Monitor for label drift. Run the same evaluation on a held-out labeled set before and after pseudo-labeling.

---

#### C2. Contradictory Clone Resolution (Estimated +0.1% F1)

**Problem:** 3,002 contradictory-label clones were quarantined. For the 3,002 exact duplicates with conflicting NOVA labels, majority-vote resolution can re-include some.

**Implementation:**

```python
def resolve_contradictory_clones(contra_df: pd.DataFrame) -> pd.DataFrame:
    """Resolve conflicting labels by majority vote within each barcode group."""
    resolved = (
        contra_df.groupby("code")
        .apply(lambda g: g.assign(nova_group=g["nova_group"].mode()[0]))
        .reset_index(drop=True)
    )
    # Keep only entries where majority vote was unambiguous (not a tie)
    counts = contra_df.groupby(["code", "nova_group"]).size().reset_index(name="n")
    top = counts.sort_values("n", ascending=False).groupby("code").first()
    clear_majority = top[top["n"] > top.groupby(level=0)["n"].transform("sum") * 0.6]
    return resolved[resolved["code"].isin(clear_majority.index)]
```

---

### D. Validation Methodology

> [!IMPORTANT]
> All improvements must be evaluated using the existing strict protocol:
> - Fit all feature extractors (TF-IDF, scalers) on **training partition only**
> - Tune hyperparameters using **group-aware CV within training partition**
> - Select final model configuration using **validation partition Macro F1**
> - Report final numbers using **test partition exactly once**

---

## 4. Prioritised Implementation Roadmap

| Priority | Improvement | Estimated Macro F1 Gain | Effort | File |
|---|---|---|---|---|
| 1 | A1: Additive synonym dictionary | +1.5% | Low | `feature_engineering.py` |
| 2 | B2: Soft-voting ensemble | +0.8% | Medium | `models.py` |
| 3 | A2: TF-IDF bigrams | +0.5% | Low | `feature_engineering.py` |
| 4 | B4: Stacking meta-learner | +0.5% | Medium | `models.py` |
| 5 | C1: Pseudo-labeling | +0.5–1.0% | High | `data_loader.py` |
| 6 | B1: LGBM hyperparam search | +0.4% | Medium | `models.py` |
| 7 | A5: Missing ingredient recovery | +0.4% | Low | `preprocessing.py` |
| 8 | B3: Class-weight tuning | +0.3% | Low | `models.py` |
| 9 | A3: Ingredient complexity | +0.3% | Low | `feature_engineering.py` |
| 10 | A4: Interaction features | +0.3% | Low | `feature_engineering.py` |
| 11 | C2: Clone resolution | +0.1% | Low | `preprocessing.py` |

**Realistic target Macro F1 (strict packaging regime) after top-5 improvements:** ~0.93–0.95

---

## 5. What NOT to Do

The following would inflate metrics but are scientifically invalid:

| ❌ Temptation | ❌ Why It's Wrong |
|---|---|
| Re-add `additives_tags` to raw_text mode | OFF parser-derived, not literally visible on individual package |
| Re-add `with_sweeteners` / `known_ingredients_ratio` | OFF internal taxonomy flags — not printed on package |
| Tune hyperparameters on test Macro F1 | Direct test leakage |
| Fit TF-IDF before the split | Statistical leakage (vocabulary includes test token statistics) |
| Re-add `en:nutriscore` from labels_tags | Directly derived from NOVA group — circular |
| Use SHAP values to select features after seeing test results | Post-hoc feature selection using test information |
| Use increasing `max_depth` until test accuracy improves | Overfitting to test set |

---

## 6. Expected Final Numbers (After Improvements)

| Regime | Current Macro F1 | Projected Macro F1 | Main Driver |
|---|---|---|---|
| raw_text_packaging | 0.894 | 0.910–0.920 | A1 synonyms + A2 bigrams |
| strict_packaging | 0.911 | 0.925–0.935 | B1 hyperparam + A1 synonyms |
| packaging_plus_category | 0.946 | 0.952–0.958 | B2 ensemble + B4 stacking |
| extended_metadata | 0.946 | 0.953–0.960 | B2 ensemble + B1 hyperparam |

These projections assume no data leakage and proper validation-based model selection.

---

*This plan uses only legitimate ML techniques: richer features from available text, improved hyperparameter search within the training partition, ensemble methods with validation-fitted weights, and semi-supervised learning with confidence thresholds.*
