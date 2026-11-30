"""
NOVA processing-group predictor - Streamlit demo.

    streamlit run app.py

Needs results/demo_model/nova_final_lightgbm.joblib (create it with `python train_demo_model.py`, ~5 min).
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.predict import MODEL_PATH, NUTRITION_100G_COLS, NovaPredictor, additives_from_text

st.set_page_config(page_title="NOVA predictor", page_icon="🥫", layout="wide")

NOVA = {
    1: ("Unprocessed or minimally processed", "Fresh, dried, frozen or plainly cooked foods: fruit, vegetables, milk, eggs, plain rice."),
    2: ("Processed culinary ingredient", "Substances extracted from foods and used in cooking: oils, butter, sugar, salt, flour."),
    3: ("Processed food", "Group 1 foods with added salt, sugar or oil: canned vegetables, cheese, simple bread."),
    4: ("Ultra-processed food", "Industrial formulations with additives or ingredients not used in home cooking: soft drinks, "
        "packaged snacks, reconstituted meat, flavoured yoghurts."),
}
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, NOVA 1..4
EXAMPLES_PATH = Path("results/demo_model/examples.json")
NUTR_LABELS = {"energy_kcal_100g": "Energy (kcal)", "fat_100g": "Fat (g)", "saturated_fat_100g": "Saturated fat (g)",
               "carbohydrates_100g": "Carbohydrates (g)", "sugars_100g": "Sugars (g)", "fiber_100g": "Fibre (g)",
               "proteins_100g": "Protein (g)", "salt_100g": "Salt (g)", "sodium_100g": "Sodium (g)"}


@st.cache_resource(show_spinner="Loading model...")
def load_model() -> NovaPredictor:
    return NovaPredictor(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_explainer(_lgbm):
    import shap
    return shap.TreeExplainer(_lgbm)


def pretty_feature(name: str) -> str:
    if name.startswith("text_model_p_nova"):
        return f"Ingredient-text model's P(NOVA {name[-1]})"
    if name.startswith("cat__"):
        return "Category: " + name[5:].replace("en_", "", 1).replace("_", " ")
    if name.startswith("label__"):
        return "label: " + name[7:].replace("en_", "", 1).replace("_", " ")
    if name.startswith("lang__"):
        return "language: " + name[6:]
    if name.startswith("country__"):
        return "Country: " + name[9:].replace("en_", "", 1).replace("_", " ")
    if "svd" in name:
        return f"Ingredient-text topic #{name.split('_')[-1]}"
    if name.startswith("kw_"):
        return "Ingredient keyword: " + name[3:].replace("_", " ")
    return name.replace("_100g", " /100g").replace("_", " ")


def contributions(model: NovaPredictor, X: np.ndarray, cls: int) -> pd.DataFrame:
    sv = load_explainer(model.lgbm).shap_values(X)
    vals = sv[cls - 1][0] if isinstance(sv, list) else np.asarray(sv)[0, :, cls - 1]
    df = pd.DataFrame({"feature": [pretty_feature(f) for f in model.feature_names], "value": X[0], "contribution": vals})
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index).head(10)
    df["direction"] = np.where(df["contribution"] > 0, f"pushes towards NOVA {cls}", f"pushes away from NOVA {cls}")
    return df


def proba_chart(p: np.ndarray, title: str) -> alt.Chart:
    d = pd.DataFrame({"group": [f"NOVA {k}" for k in range(1, 5)], "probability": p,
                      "name": [NOVA[k][0] for k in range(1, 5)]})
    base = alt.Chart(d, title=title).encode(
        y=alt.Y("group:N", sort=None, title=None, axis=alt.Axis(labelFontSize=12)),
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format="%", grid=True, values=[0, .25, .5, .75, 1]), title=None),
        tooltip=[alt.Tooltip("group:N"), alt.Tooltip("name:N", title="meaning"), alt.Tooltip("probability:Q", format=".1%")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("group:N", scale=alt.Scale(domain=[f"NOVA {k}" for k in range(1, 5)], range=CLASS_COLORS), legend=None))
    labels = base.mark_text(align="left", dx=4, color="#666666").encode(text=alt.Text("probability:Q", format=".1%"))
    return (bars + labels).properties(height=alt.Step(30))


def product_frame(f: dict) -> pd.DataFrame:
    row = {"product_name": f["product_name"], "ingredients_text": f["ingredients_text"], "brands": f.get("brands", ""),
           "categories_tags": f["categories_tags"], "countries_tags": f["countries_tags"], "labels_tags": f.get("labels_tags", []),
           "additives_tags": f["additives_tags"], "lang": f.get("lang", "en")}
    row.update({c: f["nutrition"].get(c) for c in NUTRITION_100G_COLS})
    return pd.DataFrame([row])


# ---------------------------------------------------------------- app
if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH}`. Create it with `python train_demo_model.py` (about 5 minutes).")
    st.stop()
model = load_model()
meta = model.meta
examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8")) if EXAMPLES_PATH.exists() else []

st.title("How processed is this food?")
st.caption("Predicts a packaged food's NOVA group (1-4) from the information on its package. "
           f"Model: ingredient-text model + LightGBM trained on {meta['train_rows']:,} Open Food Facts products - test macro F1 {meta.get('test_macro_f1_app_path', 0):.3f} on 20,000 unseen products.")

tab_pred, tab_batch, tab_about = st.tabs(["Predict a product", "Batch (CSV)", "About the model"])

with tab_pred:
    if "form" not in st.session_state:
        st.session_state.form = examples[0] if examples else {
            "product_name": "", "ingredients_text": "", "categories_tags": [], "countries_tags": [], "additives_tags": [],
            "nutrition": {}, "lang": "en"}
    if examples:
        labels = [f"{e['product_name'][:60]}  (labelled NOVA {e['true_nova']})" for e in examples]
        c1, c2 = st.columns([4, 1])
        pick_label = c1.selectbox("Load a real example from the test set (never seen in training)", labels)
        pick = labels.index(pick_label)
        c2.write("")
        c2.write("")
        if c2.button("Load example", width="stretch"):
            st.session_state.form = examples[pick]
            for k in list(st.session_state.keys()):
                if k.startswith("in_"):
                    del st.session_state[k]
            st.rerun()
    f = st.session_state.form

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Package information")
        c_name, c_brand = st.columns([3, 2])
        name = c_name.text_input("Product name", f["product_name"], key="in_name")
        brand = c_brand.text_input("Brand", f.get("brands", ""), key="in_brand")
        ingr = st.text_area("Ingredients (as printed, any language)", f["ingredients_text"], height=130, key="in_ingr",
                            help="Leave empty if the package has no ingredient list.")
        cats = st.multiselect("Categories (Open Food Facts tags)", meta["category_vocab"],
                              [c for c in f["categories_tags"] if c in meta["category_vocab"]], key="in_cats",
                              help="Type to search, e.g. 'sodas', 'olive-oils', 'yogurts'.")
        ctry = st.multiselect("Countries where sold", meta["country_vocab"],
                              [c for c in f["countries_tags"] if c in meta["country_vocab"]], key="in_ctry")
        c_lab, c_lang = st.columns([3, 1])
        labels = c_lab.multiselect("Labels on the package (e.g. organic)", meta.get("label_vocab", []),
                                   [t for t in f.get("labels_tags", []) if t in meta.get("label_vocab", [])], key="in_labels")
        lang_opts = list(meta.get("lang_vocab", ["en"])) + ["other"]
        lang0 = f.get("lang", "en") if f.get("lang", "en") in lang_opts else "other"
        lang = c_lang.selectbox("Language", lang_opts, index=lang_opts.index(lang0), key="in_lang")
        auto_add = additives_from_text(ingr)
        st.caption("Additives detected from E-numbers in the ingredients: " + (", ".join(auto_add) if auto_add else "none"))
        example_extra = sorted(set(f["additives_tags"]) - set(additives_from_text(f["ingredients_text"])))
        add_txt = st.text_input("Extra additive tags (optional; e.g. en:e330 for 'citric acid' written by name)",
                                ", ".join(example_extra), key="in_add")
        with st.expander("Nutrition per 100 g (leave blank if not on the package)", expanded=False):
            cols = st.columns(3)
            nutr = {}
            for i, c in enumerate(NUTRITION_100G_COLS):
                v = f["nutrition"].get(c)
                nutr[c] = cols[i % 3].number_input(NUTR_LABELS[c], value=None if v is None or pd.isna(v) else float(v),
                                                   min_value=0.0, step=0.1, format="%.2f", key=f"in_{c}")

    product = {"product_name": name, "brands": brand, "labels_tags": labels, "ingredients_text": ingr, "categories_tags": cats, "countries_tags": ctry,
               "additives_tags": sorted(set(auto_add) | {t.strip().lower() for t in add_txt.split(",") if t.strip()}), "nutrition": nutr, "lang": lang}
    res = model.predict(product_frame(product))
    p, cls = res["proba"][0], int(res["pred"][0])

    with right:
        st.subheader("Prediction")
        st.markdown(f"### NOVA {cls} - {NOVA[cls][0]}")
        st.caption(NOVA[cls][1])
        conf = float(p.max())
        m1, m2 = st.columns(2)
        m1.metric("Confidence", f"{conf:.1%}")
        if "true_nova" in f and name == f["product_name"] and ingr == f["ingredients_text"]:
            m2.metric("Open Food Facts label", f"NOVA {f['true_nova']}",
                      "matches" if f["true_nova"] == cls else "differs", delta_color="normal" if f["true_nova"] == cls else "inverse")
        if conf < 0.7:
            st.warning("Low confidence: the model is unsure between groups. In testing, accuracy on products below "
                       "70% confidence is much lower; treat this as a guess.")
        if not cats:
            st.warning("No categories selected. In Open Food Facts every product without categories is labelled NOVA 4, "
                       "and the model learned that shortcut - it will lean towards NOVA 4. Add at least one category for "
                       "a reliable prediction.")
        if not ingr.strip():
            st.info("No ingredient list: in the training data, NOVA 3 and 4 never occur without ingredients, so the "
                    "model can only reliably distinguish NOVA 1 from 2 here.")
        st.altair_chart(proba_chart(p, "Final model: probability per group"), width="stretch")
        st.altair_chart(proba_chart(res["text_proba"][0], "Ingredient-text model alone (an input to the final model)"),
                        width="stretch")

    st.subheader(f"Why NOVA {cls}? Top 10 factors for this product")
    contrib = contributions(model, res["X"], cls)
    chart = alt.Chart(contrib).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=360, labelFontSize=12)),
        x=alt.X("contribution:Q", title=f"contribution to NOVA {cls} score (SHAP, log-odds)"),
        color=alt.Color("direction:N", scale=alt.Scale(range=["#257de0", "#ec4647"],
                        domain=[f"pushes towards NOVA {cls}", f"pushes away from NOVA {cls}"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["feature", alt.Tooltip("value:Q", title="feature value", format=".3g"), alt.Tooltip("contribution:Q", format=".3f")],
    ).properties(height=alt.Step(28))
    st.altair_chart(chart, width="stretch")
    st.caption("SHAP values of the LightGBM for this single product. 'Ingredient-text model' factors summarise the whole "
               "ingredient list and category tags; the other factors are the engineered package features.")

with tab_batch:
    st.write("Upload a CSV with any of these columns (one product per row): `product_name`, `ingredients_text`, "
             "`categories_tags` and `countries_tags` (comma-separated OFF tags, e.g. `en:sodas`), `additives_tags` "
             "(optional; derived from E-numbers if absent), and nutrition per 100 g: " + ", ".join(f"`{c}`" for c in NUTRITION_100G_COLS) + ".")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        for c in ("categories_tags", "countries_tags", "additives_tags"):
            if c in raw.columns:
                raw[c] = raw[c].fillna("").apply(lambda s: [t.strip() for t in str(s).split(",") if t.strip()])
        if "additives_tags" not in raw.columns:
            raw["additives_tags"] = raw.get("ingredients_text", pd.Series("", index=raw.index)).fillna("").apply(additives_from_text)
        out = model.predict(raw)
        result = raw[[c for c in ("product_name", "ingredients_text") if c in raw.columns]].copy()
        result["predicted_nova"] = out["pred"]
        for k in range(4):
            result[f"p_nova{k + 1}"] = out["proba"][:, k].round(4)
        st.dataframe(result, width="stretch")
        st.download_button("Download predictions (CSV)", result.to_csv(index=False).encode("utf-8"), "nova_predictions.csv", "text/csv")

with tab_about:
    st.markdown(f"""
**Model.** {meta['model']}, trained on {meta['train_rows']:,} Open Food Facts products (group-disjoint from the test set).
A calibrated LinearSVC reads the ingredient text (word and character n-grams) plus category/country tags; its four class
probabilities are added to ~305 engineered features (nutrition, additive and ingredient cues, categories, countries,
product name, brand, labels, language) and a LightGBM makes the final prediction.

**Accuracy.** Test macro F1 **{meta.get('test_macro_f1_app_path', 0):.4f}** on 20,000 unseen products, computed through
this app's own code path ({meta.get('agreement_with_recorded_predictions', 0):.2%} identical to the predictions reported
in the project). Per class (report): NOVA 1 F1 0.96, NOVA 2 0.99, NOVA 3 0.94, NOVA 4 0.99.

**What the labels are.** Open Food Facts assigns NOVA groups with a rule-based algorithm applied to crowd-sourced package
data. The model learns that algorithm from package information; it is not an expert nutritional assessment.

**Limits.**
- Additive tags are inferred only from explicit E-numbers (e.g. *E330*); Open Food Facts also recognises additive names.
- Without an ingredient list, the model cannot detect processed / ultra-processed foods.
- Categories strongly influence NOVA 1 vs 2; leaving them empty lowers accuracy for those groups.
- Rare languages are less accurate than English or French.
""")
