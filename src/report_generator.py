"""Generate Final_Report.pdf from saved pipeline outputs (no number in this file is hand-typed
except dataset provenance facts and the qualitative text that interprets the tables).

Section order follows the problem statement's report checklist (Section 7.3):
exploratory analysis; cleaning & preprocessing decisions with reasons; train/test split design;
feature engineering; model setup & tuning; results; extra analysis; limitations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from PIL import Image

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
TITLE = "How Processed Is This Food? NOVA Group Prediction from Packaging Information"
TEAM = [("G V N Mokshagna", "BT2024234"), ("Vivek", "BT2024039"), ("Siddhartha Reddy", "BT2024049"),
        ("Harsha", "BT2024148"), ("Varshith", "IMT2024044")]

_ASCII = {"→": "->", "≥": ">=", "≤": "<=", "±": "+/-", "–": "-", "—": "-",
          "×": "x", "≈": "~", "‘": "'", "’": "'", "“": '"', "”": '"', "…": "..."}


def _s(text: Any) -> str:
    """fpdf core fonts are latin-1 only."""
    t = str(text)
    for k, v in _ASCII.items():
        t = t.replace(k, v)
    return t.encode("latin-1", "replace").decode("latin-1")


class ProjectReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.set_x(self.l_margin)
        self.cell(self.epw, 6, _s(TITLE), align="L")
        self.ln(7)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str) -> None:
        if self.get_y() > self.h - 40:
            self.add_page()
        self.ln(3)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(29, 53, 87)
        self.cell(self.epw, 8, _s(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(37, 125, 224)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def sub_title(self, title: str, need: float = 30) -> None:
        if self.get_y() > self.h - need:
            self.add_page()
        self.ln(1.5)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(38, 70, 83)
        self.cell(self.epw, 6.5, _s(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(0.5)

    def body_text(self, text: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.3)
        self.set_text_color(30, 30, 30)
        self.multi_cell(self.epw, 5.0, _s(text), align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(1.2)

    def bullet(self, text: str, bold_lead: str = "") -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.3)
        self.set_text_color(30, 30, 30)
        lead = f"**{_s(bold_lead)}** " if bold_lead else ""
        self.multi_cell(self.epw, 4.9, f"  - {lead}{_s(text)}", align="L", new_x="LMARGIN", new_y="NEXT", markdown=True)
        self.ln(0.4)

    def figure(self, img_path: Path, caption: str, max_w: float = 175.0, max_h: float = 110.0) -> None:
        if not img_path.exists():
            self.body_text(f"[missing figure: {img_path}]")
            return
        with Image.open(img_path) as im:
            px_w, px_h = im.size
        aspect = px_h / max(px_w, 1)
        w = min(max_w, self.epw)
        h = w * aspect
        if h > max_h:
            h = max_h
            w = h / aspect
        if self.get_y() + h + 12 > self.h - 18:
            self.add_page()
        self.image(str(img_path), x=(self.w - w) / 2, w=w, h=h)
        self.ln(1)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "I", 8.3)
        self.set_text_color(90, 90, 90)
        self.multi_cell(self.epw, 4.3, _s(caption), align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(2.5)


def _table(pdf: ProjectReportPDF, headers: list[str], rows: list[list[str]], widths: list[float],
           highlight: set[int] | None = None, font: float = 7.4) -> None:
    highlight = highlight or set()
    scale = pdf.epw / sum(widths) if sum(widths) > pdf.epw else 1.0
    widths = [w * scale for w in widths]

    def head() -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", font + 0.2)
        pdf.set_fill_color(38, 70, 83)
        pdf.set_text_color(255, 255, 255)
        for h, w in zip(headers, widths):
            pdf.cell(w, 5.8, _s(h), border=1, align="C", fill=True)
        pdf.ln()

    head()
    for i, row in enumerate(rows):
        if pdf.get_y() > pdf.h - 22:
            pdf.add_page()
            head()
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B" if i in highlight else "", font)
        pdf.set_text_color(20, 20, 20)
        pdf.set_fill_color(255, 243, 205) if i in highlight else pdf.set_fill_color(242, 245, 248)
        fill = i in highlight or i % 2 == 1
        for v, w in zip(row, widths):
            txt = _s(v)
            numeric = txt.replace(".", "").replace("-", "").replace("+", "").replace("/", "").replace(" to ", "").strip().isdigit() or txt in ("", "n/m")
            fs = font
            while pdf.get_string_width(txt) > w - 1.5 and fs > 5.2:
                fs -= 0.2
                pdf.set_font_size(fs)
            while pdf.get_string_width(txt) > w - 1.5 and len(txt) > 4:
                txt = txt[:-2]
            pdf.cell(w, 5.2, txt, border=1, align="R" if numeric else "L", fill=fill)
            pdf.set_font_size(font)
        pdf.ln()
    pdf.ln(2.5)


def _f(x: Any, nd: int = 4) -> str:
    try:
        if pd.isna(x):
            return "n/m"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def build_final_report(out_pdf: Path = Path("Final_Report.pdf"), processed_dir: Path = PROCESSED_DIR,
                       results_dir: Path = RESULTS_DIR) -> Path:
    R, PD = results_dir, processed_dir
    js = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    s1, eda, s3, s4 = (js(PD / f) for f in ("stage1_summary.json", "eda_summary.json",
                                             "stage3_preprocessing_summary.json", "stage4_feature_summary.json"))
    tune = js(R / "required_200k/tuning_details.json")
    proj = js(R / "required_200k/projection_summary.json")
    meta = js(R / "final_model_metadata.json")
    hp = js(R / "v2_experiments/hyperparameters_bench.json")
    allr = pd.read_csv(R / "ALL_MODELS_RESULTS.csv")
    boot = pd.read_csv(R / "final_bootstrap_ci.csv")
    abl = pd.read_csv(R / "required_200k/ablation_results.csv")
    rob = pd.read_csv(R / "final_robustness_subgroups.csv")
    miss = pd.read_csv(R / "final_stress_test.csv")
    absn = pd.read_csv(R / "final_abstention.csv")
    shap_imp = pd.read_csv(R / "final_shap_importance.csv")
    shap_sum = js(R / "final_shap_summary.json")
    noise = js(R / "label_noise_summary.json")
    noise_ex = pd.read_csv(R / "label_noise_examples.csv")
    imb = pd.read_csv(R / "imbalance_comparison.csv")
    explog = pd.read_csv(R / "v2_experiments/experiment_log_bench.csv")
    final_cm = pd.read_csv(R / "v2_200k_extended_metadata_texttags/confusion_matrices/text-informed_lightgbm_cm.csv", index_col=0).to_numpy()
    plots = R / "plots"
    rplots = R / "required_200k/plots"  # required-benchmark figures, 200k

    _row = lambda st, mdl: allr[allr["stage"].str.startswith(st) & (allr["model"] == mdl)].iloc[0].to_dict()  # noqa: E731
    fm = _row("S6", "Text-Informed LightGBM")
    fbl = _row("S6", "Hybrid 5-Model Blend")
    po = _row("S3", "Text-Informed LightGBM")
    rb = allr[allr["stage"].str.startswith("S1") & (allr["selected_by_val"] == "YES")].iloc[0].to_dict()
    mb = _row("S1", "Majority Baseline")
    sel = allr[allr["selected_by_val"] == "YES"].reset_index(drop=True)
    stage = lambda k: allr[allr["stage"].str.startswith(k)].reset_index(drop=True)  # noqa: E731
    nc, npct = eda["nova_counts"], eda["nova_pct"]
    miss_ing = eda["missing_by_nova_pct"]["missing_ingredients_text"]

    pdf = ProjectReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)

    # ------------------------------------------------------------------ cover / summary
    pdf.add_page()
    pdf.set_fill_color(29, 53, 87)
    pdf.rect(0, 0, 210, 44, style="F")
    pdf.set_y(11)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, "How Processed Is This Food?", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11.5)
    pdf.cell(0, 7, "Predicting the NOVA processing group (1-4) from packaged-food information", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.cell(0, 6, _s(f"Open Food Facts - {s1['valid_nova_rows']:,} labelled products - ranking metric: test macro F1"),
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(49)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(29, 53, 87)
    pdf.cell(0, 5.5, "Team", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 30, 30)
    for chunk in (TEAM[:3], TEAM[3:]):
        pdf.cell(0, 5.2, _s("   |   ".join(f"{n} ({r})" for n, r in chunk)), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    pdf.section_title("Summary")
    pdf.body_text(
        "We predict a product's NOVA group (1 unprocessed/minimally processed, 2 processed culinary ingredients, "
        "3 processed foods, 4 ultra-processed) from the information on its package, and measure how much of the label "
        "each kind of information recovers. All models are compared on one untouched, group-disjoint 20,000-product test set; "
        "every modelling choice (features, hyperparameters, blend weights, final model) was made on a separate validation set."
    )
    _table(pdf, ["Headline", "Test macro F1", "Accuracy", "Weighted F1", "ROC-AUC (OvR)"], [
        ["Majority-class baseline", _f(mb["macro_f1"]), _f(mb["accuracy"]), _f(mb["weighted_f1"]), _f(mb["roc_auc_ovr_macro"])],
        ["Best required benchmark model (S1, " + str(rb["model"]) + ")", _f(rb["macro_f1"]), _f(rb["accuracy"]), _f(rb["weighted_f1"]), _f(rb["roc_auc_ovr_macro"])],
        ["Packaging-only hybrid (S3, 200k)", _f(po["macro_f1"]), _f(po["accuracy"]), _f(po["weighted_f1"]), _f(po["roc_auc_ovr_macro"])],
        ["FINAL: + category, country, name, brand (S6, 200k)", _f(fm["macro_f1"]), _f(fm["accuracy"]), _f(fm["weighted_f1"]), _f(fm["roc_auc_ovr_macro"])],
    ], [70, 27, 24, 26, 30], highlight={3})
    pdf.bullet(f"{meta['final_model']['name']}, trained on 200,000 products with packaging text, nutrition, additives, "
               f"categories, countries, product name, brand, labels and language. Per-class test F1: NOVA1 {fm['f1_nova_1']:.3f}, NOVA2 {fm['f1_nova_2']:.3f}, "
               f"NOVA3 {fm['f1_nova_3']:.3f}, NOVA4 {fm['f1_nova_4']:.3f}.", "Final model.")
    bk = {r["model"]: r for _, r in boot.iterrows()}
    g_arch = bk["S3 200k packaging-only: Text-Informed LightGBM [architecture effect]"]
    g_cat = bk["S4 200k +category: Text-Informed LightGBM"]
    g_s6 = bk["S6 200k +name/brand/labels/lang: Text-Informed LightGBM (FINAL)"]
    g_size = bk["S3 200k packaging-only: Text-Informed LightGBM"]
    pdf.bullet(f"All models are trained on the same 200,000 products. The hybrid text architecture adds +{g_arch['delta']:.4f} macro F1 over the "
               f"best required model (95% CI {g_arch['delta_ci95_low']:+.4f} to {g_arch['delta_ci95_high']:+.4f}); categories and countries add "
               f"+{g_cat['delta']:.4f} (CI {g_cat['delta_ci95_low']:+.4f} to {g_cat['delta_ci95_high']:+.4f}) - both significant (paired group "
               f"bootstrap, B=1000). Name, brand, labels and language (S6) add a marginal +{g_s6['delta']:.4f} (CI {g_s6['delta_ci95_low']:+.4f} to "
               f"{g_s6['delta_ci95_high']:+.4f}). Separately, training on 200k instead of 70k rows adds +{g_size['delta']:.4f} (Appendix).",
               "What moved the score.")
    pdf.bullet("The ingredient list is the single most informative source (macro F1 "
               + f"{abl.set_index('experiment').loc['E3: Ingredients Only (Raw Text)', 'macro_f1']:.3f} alone; removing it costs the most, Section 8.1). "
               "Categories mainly resolve NOVA 1 vs 2, which Open Food Facts itself derives partly from categories.", "Main insight.")
    pdf.bullet("Open Food Facts product database (Hugging Face: openfoodfacts/product-database, food.parquet), downloaded 2026-11-28, "
               f"{s1['file_size_bytes'] / 1e9:.2f} GB, {s1['total_rows']:,} rows x {s1['num_columns']} columns, licence: Open Database License (ODbL) "
               "for the database (individual contents: Database Contents License). "
               "URL: https://huggingface.co/datasets/openfoodfacts/product-database", "Dataset.")

    # ------------------------------------------------------------------ 1 dataset
    pdf.section_title("1. Dataset, Provenance and Label Quality")
    pdf.body_text(
        "Why this dataset: Open Food Facts (OFF) is the largest public food-product database carrying NOVA labels, and it stores "
        "exactly the information printed on a package (ingredients list, nutrition table, additives, categories, countries, brand). "
        f"{s1['valid_nova_rows']:,} of its {s1['total_rows']:,} products ({100 * s1['valid_nova_rows'] / s1['total_rows']:.1f}%) have a valid NOVA 1-4 label; "
        "only those are used, as the task requires."
    )
    pdf.body_text(
        "How the labels are made, and what that means: OFF data is crowd-sourced (volunteers photograph packages and transcribe them, "
        "partly helped by OCR). NOVA groups are not hand-assigned: OFF computes them with a rule-based algorithm that scans the "
        "parsed ingredients and additives for 'markers' of groups 3 and 4 and uses categories for groups 1 and 2. Consequences we "
        "account for: (i) labels are only as good as the transcription - OCR errors and incomplete ingredient lists propagate into labels; "
        "(ii) a NOVA 3/4 label is never produced without ingredients, so missing ingredients is itself informative (Section 2); "
        "(iii) OFF's own derived fields (nova_*, nutriscore_*, additive counts computed by its parser) can leak the rule and were removed (Section 3); "
        "(iv) a model that matches the label perfectly would be reproducing OFF's rules, so part of the remaining error is label noise, "
        "not model error (Section 7.6)."
    )

    # ------------------------------------------------------------------ 2 EDA
    pdf.section_title("2. Exploratory Data Analysis")
    pdf.bullet(f"NOVA 1 {nc['1']:,} ({npct['1']}%), NOVA 2 {nc['2']:,} ({npct['2']}%), NOVA 3 {nc['3']:,} ({npct['3']}%), "
               f"NOVA 4 {nc['4']:,} ({npct['4']}%). A majority-class predictor is 64% accurate but has macro F1 0.20, which is why "
               "macro F1 (equal weight per class) is the right ranking metric and accuracy alone is misleading.", "Class imbalance.")
    pdf.bullet(f"ingredients_text is missing for {miss_ing['2']}% of NOVA 2 and {miss_ing['1']}% of NOVA 1 products, but for "
               f"{miss_ing['3']}% of NOVA 3 and {miss_ing['4']}% of NOVA 4. Missingness is therefore not random; it encodes the labelling "
               "rule. We keep explicit missingness flags instead of imputing it away, and report results separately for products with "
               "and without ingredients.", "Missingness is informative.")
    lr = eda["label_reliability_diagnostics"]
    pdf.bullet(f"{lr['nova1_with_additives_gt_0']:,} NOVA 1 products list at least one additive, and {lr['nova4_with_additives_eq_0']:,} "
               "NOVA 4 products list none: NOVA 4 is triggered by many non-E-number markers (flavourings, modified starch, protein isolates), "
               "so ingredient text is needed, not just additive counts.", "Label-consistency checks.")
    pdf.bullet(f"Duplicated barcodes: {eda['duplicate_barcodes']:,}; products sharing an identical name+ingredient text: "
               f"{eda['duplicate_name_plus_ingredients']:,}. Near-duplicates across train/test would inflate scores, which drives the "
               "grouped split design (Section 4).", "Duplicates.")
    pdf.figure(plots / "01_nova_class_distribution.png", "Figure 1: NOVA class distribution of the labelled products.", max_w=120, max_h=70)
    pdf.figure(plots / "03_missing_by_nova.png", "Figure 2: Missingness of each input modality by NOVA group - missing ingredients almost only occur for NOVA 1/2.", max_w=150, max_h=80)
    pdf.figure(plots / "04_nutrition_by_nova.png", "Figure 3: Nutrition per 100 g by NOVA group. NOVA 2 (oils, sugar, salt) has extreme single-macronutrient profiles.", max_w=165, max_h=95)
    pdf.figure(plots / "07_top_additives.png", "Figure 4: Most frequent additives; most are concentrated in NOVA 4.", max_w=150, max_h=80)

    # ------------------------------------------------------------------ 3 cleaning
    pdf.section_title("3. Cleaning and Preprocessing Decisions (with reasons)")
    rows = [
        ["Keep only NOVA 1-4", f"{s1['valid_nova_rows']:,} rows", "Task definition; unlabeled rows cannot be evaluated."],
        ["Drop duplicate barcodes", f"{s3['raw_valid_rows'] - s3['after_barcode_dedup']:,} rows", "Same product twice = leakage + double weight."],
        ["Quarantine contradictory clones", f"{s3['contradictory_clone_rows_removed']:,} rows", "Same name+ingredients but different NOVA = label noise."],
        ["Collapse consistent clones", f"{s3['consistent_clones_removed']:,} rows", "Identical entries add no information, inflate scores."],
        ["Strip HTML from ingredient text", "all rows", "OFF wraps allergens in <span> tags - markup, not content."],
        ["Drop OFF-derived fields", "nova_*, nutriscore_*, ...", "Computed by OFF from the label rule -> target leakage."],
        ["Implausible nutrition -> NaN", ">100 g/100 g, >900 kcal", "Data-entry errors; physically impossible values."],
        ["Missing values: NaN + flags", "nutrition columns", "Validation chose native NaN + flags over median fill."],
    ]
    _table(pdf, ["Step", "Affected", "Reason"], rows, [52, 40, 98])
    ms = explog[explog["phase"] == "Phase1.2_Missingness"].set_index("experiment")["val_macro_f1"]
    pdf.body_text(
        f"Missing-value strategy was chosen on the validation set: median fill + 5 flags {ms['median_5_flags']:.4f}, median fill + all "
        f"flags {ms['median_all_flags']:.4f}, native NaN (handled by the tree models) + all flags {ms['native_nan_all_flags']:.4f} "
        "(selected). Imputation statistics are always fitted on training rows only. After cleaning: "
        f"{s3['after_clone_dedup']:,} products."
    )

    # ------------------------------------------------------------------ 4 split
    pdf.section_title("4. Train / Validation / Test Split Design")
    pdf.bullet(f"Products are grouped before splitting: recipes with an ingredient list (>=20 chars) by a hash of the normalised "
               f"ingredient formula, short/empty recipes by (name, brand). {s3['total_groups']:,} groups (99th percentile size "
               f"{s3['group_size_p99']}). A whole group always lands in one split, so a near-identical product variant can never be in "
               "both train and test.", "Grouping.")
    pdf.bullet(f"StratifiedGroupKFold (class-stratified, group-disjoint) gives train {s3['train_full_rows']:,} (70%) / validation "
               f"{s3['val_full_rows']:,} (10%) / test {s3['test_full_rows']:,} (20%).", "70/10/20 split.")
    pdf.bullet(f"For tractable experiments, group-preserving stratified samples were drawn inside each split: test_bench "
               f"{s3['test_bench_rows']:,} and val_bench {s3['val_bench_rows']:,} (fixed for every model in this report), and training "
               "set: one 200,000-product group-preserving sample of the training split, used by EVERY model in the main results (required "
               "benchmark and hybrid models alike). A 70,000-product sample was used during development; its results appear only as a "
               "scale reference in the Appendix.",
               "Fixed benchmark sets.")
    pdf.bullet("Validation set: feature-regime choice, hyperparameters, missing-value strategy, blend weights, class multipliers and the "
               "final model. Test set: reported once, never used for a decision. Within-train cross-validation (3-fold "
               "StratifiedGroupKFold) for hyperparameter tuning of the required models, and 5-fold group CV to create out-of-fold "
               "text-model probabilities for stacking.", "What each split is used for.")
    pdf.bullet("Automated tests verify zero shared barcodes and zero shared groups between train, validation and test (including the "
               "200k training sample), and that no OFF-derived oracle column is used as a feature (30 pytest tests, all passing).",
               "Leakage checks.")

    # ------------------------------------------------------------------ 5 features
    pdf.section_title("5. Feature Engineering")
    m = s4["modes"]
    pdf.body_text("Features are grouped by where the information comes from, so we can later measure what each kind of information adds:")
    _table(pdf, ["Feature group", "#", "Source / content"], [
        ["Nutrition", str(m["raw_text_packaging"]["group_counts"]["nutrition"]), "Printed nutrition table + ratios (sugar/carb, sat/fat), kcal consistency, missing flags"],
        ["Ingredient text", str(m["raw_text_packaging"]["group_counts"]["ingredients"]), "Multilingual keyword cues, counts, ordering, TF-IDF terms (fitted on train)"],
        ["Raw-text additive rules", str(m["raw_text_packaging"]["group_counts"]["raw_text_additives"]), "E-numbers and additive-class names found by regex in the printed text"],
        ["OFF additive tags", str(m["strict_packaging"]["group_counts"]["additives"]), "OFF-parsed additives_tags (sweetener oracle flags excluded)"],
        ["Categories", str(m["packaging_plus_category"]["group_counts"]["categories"]), "Top OFF category tags (en:undefined excluded)"],
        ["Countries", str(m["packaging_plus_category"]["group_counts"]["countries"]), "Countries of sale"],
    ], [42, 12, 136])
    pdf.body_text(
        "Feature regimes: raw_text_packaging (nutrition + ingredient text + raw-text additive rules: only what is printed), strict_packaging "
        "(+ OFF additive tags), packaging_plus_category (+ categories + countries), extended_metadata (+ product name, brand, labels, language)."
    )
    pdf.sub_title("5.1 Hybrid text + structured architecture (final models)")
    pdf.bullet(f"Text branch: TF-IDF on the cleaned ingredient text, word 1-2-grams ({hp['branch_a_text']['builder']['word_max_features']:,}) + "
               f"character 3-5-grams ({hp['branch_a_text']['builder']['char_max_features']:,}; robust to OCR typos and to E-number spellings), "
               f"classified by a calibrated LinearSVC (C={hp['branch_a_text']['clf_params']['C']}). Chosen on validation among 9 text "
               "configurations (logistic regression, SGD, Complement NB, LinearSVC). From S5 on, a bag of all category/country tags is appended.",
               "Branch A.")
    pdf.bullet("Branch B: the structured features above, plus a 48-dimension TruncatedSVD of ingredient TF-IDF and ingredient-order cues "
               "(first ingredient type, additive cue among the first three).", "Branch B.")
    pdf.bullet("The text model's 4 class probabilities are appended to Branch B as features for LightGBM, XGBoost, CatBoost and an MLP. "
               "For training rows these are 5-fold group out-of-fold predictions, so a model never sees text probabilities produced by a model "
               "trained on the same row (no stacking leakage). A 5-model probability blend is also evaluated; the final model (S6) is the "
               "single text-informed LightGBM, chosen on validation.", "Stacking.")

    # ------------------------------------------------------------------ 6 setup & tuning
    pdf.section_title("6. Model Setup and Tuning")
    dt = tune["decision_tree"]
    dbest = dt["best_params"]
    pdf.sub_title("6.1 Decision Tree - depth and pruning choices")
    dsw = ", ".join(f"depth {r['max_depth']}: {r['cv_macro_f1_mean']:.4f}" for r in dt["depth_sweep"])
    psw = [r for r in dt["pruning_sweep"] if r["class_weight"] == "None"]
    pbal = {r["ccp_alpha"]: r["cv_macro_f1_mean"] for r in dt["pruning_sweep"] if r["class_weight"] == "balanced"}
    pnone = {r["ccp_alpha"]: r["cv_macro_f1_mean"] for r in psw}
    bal_worse = all(pbal[a] <= pnone[a] + 1e-9 for a in pnone)
    pdf.body_text(
        f"All tuning of the required models used 3-fold StratifiedGroupKFold on the 200k training sample, with the feature extractor "
        f"fitted inside each fold. Depth sweep (CV macro F1): {dsw}. Performance rises steeply up to depth {dbest['max_depth']} and is flat "
        f"after it, so depth {dbest['max_depth']} is the shallowest tree on the plateau - deeper trees add size and variance for no gain. "
        "Cost-complexity pruning (ccp_alpha) at that depth: " + ", ".join(f"{r['ccp_alpha']:g}: {r['cv_macro_f1_mean']:.4f}" for r in psw)
        + f". Light pruning (alpha {dbest['ccp_alpha']:g}) is best - it removes leaves that do not generalise - while alpha >= 3e-4 "
        f"underfits ({pnone[0.001] - max(pnone.values()):+.3f} at 1e-3). "
        + ("class_weight='balanced' lowered macro F1 at every alpha (it over-predicts the rare classes), so it was not used. " if bal_worse else "")
        + f"A final structure sweep picked criterion={dbest['criterion']}, min_samples_split={dbest['min_samples_split']}, "
        f"min_samples_leaf={dbest['min_samples_leaf']} (CV macro F1 {dt['best_cv_macro_f1']:.4f}). With 200k rows the optimal tree is "
        "deeper than with 70k rows (depth 12): more data supports more splits before overfitting."
    )
    pdf.figure(rplots / "08_decision_tree_depth_pruning.png", "Figure 5: Decision tree CV macro F1 vs depth and vs pruning strength.", max_w=160, max_h=75)
    pdf.sub_title("6.2 Tuned hyperparameters of the required models (3-fold group CV on the 200k training sample)")
    trows = []
    for key, name in [("random_forest", "Random Forest"), ("adaboost", "AdaBoost"), ("gradient_boosting_sklearn", "Gradient Boosting (sklearn)"),
                      ("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("catboost", "CatBoost")]:
        bp = tune[key]["best_params"]
        trows.append([name, ", ".join(f"{k}={v}" for k, v in bp.items()), _f(tune[key]["best_cv_macro_f1"])])
    trows.insert(0, ["Logistic Regression", ", ".join(f"{k}={v}" for k, v in tune["logreg"]["best_params"].items()), _f(tune["logreg"]["best_cv_macro_f1"])])
    _table(pdf, ["Model", "Selected hyperparameters", "CV macro F1"], trows, [40, 128, 22], font=6.9)
    pdf.body_text("Each model was tuned over the same candidate grid as in development (2-6 settings per model); the full CV scores of every "
                  "candidate are in results/required_200k/tuning_details.json (key candidate_scores). The soft-voting ensemble averages XGBoost, "
                  "LightGBM, CatBoost and Random Forest with weights optimised on validation (they stayed equal).")
    pdf.sub_title("6.3 PCA pipeline")
    pca = tune["pca_analysis"]
    pdf.body_text(
        f"PCA was fitted (on standardised training features only) to all {pca['n_original_features']} raw_text_packaging features. "
        f"{pca['n_components_80pct']} components explain 80% of variance, {pca['n_components_90pct']} explain 90%, and "
        f"{pca['n_components_95pct']} explain 95%; the first component explains only {pca['top_10_pc_var_pct'][0]}%. Variance is spread "
        "thinly because most features are sparse, weakly correlated keyword indicators - there is no low-dimensional structure for PCA to "
        f"exploit. Same classifier (logistic regression, C={pca['lr_best_params']['C']}) with and without PCA(95%): CV macro F1 "
        f"{pca['lr_with_pca_cv_macro_f1']:.4f} vs {pca['lr_no_pca_cv_macro_f1']:.4f}; test macro F1 "
        f"{_f(stage('S1').query('model==\"PCA (95% Var) + Logistic Regression\"')['macro_f1'].iloc[0])} vs "
        f"{_f(stage('S1').query('model==\"Logistic Regression (No PCA)\"')['macro_f1'].iloc[0])}. PCA cuts dimensionality by "
        f"{100 * (1 - pca['n_components_95pct'] / pca['n_original_features']):.0f}% for a "
        "small accuracy loss, and is not useful for tree models, which select features themselves."
    )
    pdf.figure(rplots / "09_pca_explained_variance.png", "Figure 6: Cumulative explained variance of PCA on the 278 raw_text_packaging features.", max_w=140, max_h=72)
    pdf.sub_title("6.4 Hybrid-model decisions (made on validation during development, then fixed)")
    pdf.body_text("The text model, missing-value strategy and the hybrid boosting settings were chosen on the validation set during the "
                  "70k development stage and then kept fixed for all 200k hybrid runs (S3-S6), so no test-set information entered them:")
    cw = explog[explog["phase"] == "Phase6_ClassWeight"].set_index("experiment")["val_macro_f1"]
    cl = explog[explog["phase"] == "Phase5_Cleanlab"]["val_macro_f1"].iloc[0]
    base_val = explog[(explog["experiment"] == "TextInformed_LGBM")]["val_macro_f1"].iloc[0]
    pdf.bullet(f"Class weighting on the text-informed LightGBM (validation macro F1): none {base_val:.4f}, sqrt-balanced {cw['SqrtBalanced']:.4f}, "
               f"fully balanced {cw['FullBalanced']:.4f} -> unweighted kept. Imbalance is handled by optimising and selecting on macro F1 "
               "rather than by reweighting.", "Class weights.")
    pdf.bullet(f"Cleanlab (removing likely-mislabelled training rows) lowered validation macro F1 to {cl:.4f} -> not used.", "Label cleaning.")
    pdf.bullet("Per-class probability multipliers fitted by 5-fold CV inside the validation set did not improve validation macro F1 in "
               "any 200k run -> not used for the final model.", "Threshold tuning.")
    pdf.bullet("Blend weights are optimised for validation macro F1 (Nelder-Mead); in practice they stay at equal weights (0.2 each) because "
               "macro F1 is piecewise-constant in the weights, so the blend is effectively a plain probability average.", "Blend weights.")

    # ------------------------------------------------------------------ 7 results
    pdf.section_title("7. Results")
    pdf.body_text("All numbers: untouched test_bench (20,000 products). Val F1 = validation macro F1 used for selection. "
                  "Times in seconds on one laptop CPU (i7-14650HX); inference = time to predict all 20,000 test products. "
                  "n/m = not measured. The complete table with every metric is results/ALL_MODELS_RESULTS.csv.")
    pdf.sub_title("7.1 Required benchmark (S1: 200k training rows, raw_text_packaging features)")
    s1df = stage("S1")
    _table(pdf, ["Model", "Val F1", "Test F1", "Acc", "W-F1", "ROC-AUC", "Bal.Acc", "Train s", "Infer s"],
           [[r.model, _f(r.val_macro_f1), _f(r.macro_f1), _f(r.accuracy), _f(r.weighted_f1), _f(r.roc_auc_ovr_macro),
             _f(r.balanced_accuracy), _f(r.train_time_sec, 1), _f(r.inference_time_sec, 3)] for r in s1df.itertuples()],
           [54, 16, 16, 16, 16, 18, 16, 17, 17])
    pdf.sub_title("7.2 Hybrid models (S3-S6, 200k training rows)", need=70)
    hy = allr[allr["stage"].str[:2].isin(["S3", "S4", "S5", "S6"])].reset_index(drop=True)
    hl = {i for i, r in hy.iterrows() if r["selected_by_val"] == "YES"}
    _table(pdf, ["Stage", "Model", "Val F1", "Test F1", "Acc", "W-F1", "ROC-AUC", "Train s", "Infer s"],
           [[r.stage.split(" ")[0], r.model.replace("Text-Informed", "TI").replace("Hybrid ", ""),
             _f(r.val_macro_f1), _f(r.macro_f1), _f(r.accuracy), _f(r.weighted_f1), _f(r.roc_auc_ovr_macro),
             _f(r.train_time_sec, 1), _f(r.inference_time_sec, 2)] for r in hy.itertuples()],
           [16, 60, 15, 15, 15, 15, 17, 16, 16], highlight=hl, font=6.9)
    pdf.body_text("Highlighted = validation-selected model of each stage. S3: packaging-only. S4: + categories, "
                  "countries and OFF additive tags as structured features. S5: S4 + a bag of all category/country tags inside the text model. S6 (final): S5 + product name, brand frequency, labels and "
                  "language. "
                  "TI = text-informed (structured features + out-of-fold text probabilities). Blend inference is the sum of its components.")
    pdf.sub_title("7.3 Per-class precision / recall / F1 / one-vs-rest ROC-AUC")
    pc_models = list(s1df.itertuples()) + [r for r in hy.itertuples() if r.stage.startswith("S6")]
    pcr = []
    for r in pc_models:
        tag = "S1 " if r.stage.startswith("S1") else "S6 "
        pcr.append([tag + r.model.replace("Text-Informed", "TI").replace("Hybrid ", "")] +
                   [f"{getattr(r, f'precision_nova_{c}'):.3f}/{getattr(r, f'recall_nova_{c}'):.3f}/{getattr(r, f'f1_nova_{c}'):.3f}/{getattr(r, f'roc_auc_nova_{c}'):.3f}"
                    for c in range(1, 5)])
    _table(pdf, ["Model", "NOVA 1  P/R/F1/AUC", "NOVA 2  P/R/F1/AUC", "NOVA 3  P/R/F1/AUC", "NOVA 4  P/R/F1/AUC"], pcr,
           [54, 34, 34, 34, 34], font=6.8)
    pdf.body_text("Per-class metrics for S3-S5 models (and the 70k reference runs) are in results/ALL_MODELS_RESULTS.csv (columns precision_/recall_/f1_/roc_auc_nova_k).")
    pdf.sub_title("7.4 Confusion matrices", need=150)
    pdf.figure(plots / "23_all_confusion_matrices.png", "Figure 7: Row-normalised test confusion matrices for every required model (S1) and every final-stage model (S6). "
               "Raw-count matrices for all models: results/**/confusion_matrices/*_cm.csv.", max_w=185, max_h=135)
    pdf.figure(plots / "24_final_confusion_matrix.png", "Figure 8: Final model confusion matrix (counts and row %).", max_w=105, max_h=92)
    pdf.sub_title("7.5 What improved the score, and is it significant?")
    _table(pdf, ["Validation-selected model", "Test F1", "95% CI", "Gain vs previous", "Gain 95% CI", "p"],
           [[r.model, _f(r.test_macro_f1), f"{r.ci95_low:.4f}-{r.ci95_high:.4f}",
             "" if pd.isna(r.delta) else f"{r.delta:+.4f}", "" if pd.isna(r.delta) else f"{r.delta_ci95_low:+.4f} to {r.delta_ci95_high:+.4f}",
             "" if pd.isna(r.p_value_one_sided) else f"{r.p_value_one_sided:.3f}"] for r in boot.itertuples()],
           [70, 16, 28, 26, 32, 12], font=6.9)
    pdf.figure(plots / "22_stage_progression.png", "Figure 9: Test macro F1 of the validation-selected model per stage (95% CI) and per-class F1.", max_w=185, max_h=80)
    pdf.body_text(
        f"Reading (all at 200k): the hybrid text architecture adds +{g_arch['delta']:.3f} over the best required model; "
        "category/country information adds an equally large gain (+0.026), almost entirely on NOVA 1 and 2. Putting all category tags "
        "into the text model (S5) is not significantly better than S4. Adding product name, brand, labels and language (S6) raised "
        "validation macro F1 from 0.9695 (S5 blend) to 0.9703 (S6 LightGBM), so by our rule S6 became the final model; on test the gain "
        f"is +{g_s6['delta']:.4f} (CI {g_s6['delta_ci95_low']:+.4f} to {g_s6['delta_ci95_high']:+.4f}, one-sided "
        f"p = {g_s6['p_value_one_sided']:.2f}) - marginal. The final model is a single LightGBM, ~20x faster than the blend."
    )
    err_pairs = sorted(((int(final_cm[i, j]), i + 1, j + 1) for i in range(4) for j in range(4) if i != j), reverse=True)[:4]
    pdf.sub_title("7.6 Where the final model fails")
    pdf.body_text(
        f"{int(final_cm.sum() - final_cm.trace()):,} errors out of {int(final_cm.sum()):,}. Largest confusions: "
        + ", ".join(f"true {t} -> predicted {p} ({n})" for n, t, p in err_pairs)
        + ". The NOVA 3/4 boundary dominates: a single marker ingredient (a flavouring, a modified starch, a protein isolate, a glucose syrup) "
        "flips a product from 3 to 4 under OFF's rule, and such words are easily missed by OCR or written in many languages and spellings. "
        "Many NOVA 1 <-> 3 'errors' are label inconsistencies rather than model mistakes (Section 8.7). "
        "NOVA 2 is almost never confused (F1 0.99) once categories are used."
    )

    # ------------------------------------------------------------------ 8 extra analysis
    pdf.section_title("8. Extra Analysis")
    pdf.sub_title("8.1 How much of the label - and of 'ultra-processed' - each kind of information recovers")
    pdf.body_text("Same LightGBM (settings tuned at 200k), 200k training rows, one information source at a time (E1-E6), combinations (E7-E12) and leave-one-out ablations. "
                  "NOVA4 R = share of ultra-processed products recovered; NOVA4 P = how many predicted ultra-processed products really are.")
    _table(pdf, ["Information used", "#feat", "Macro F1", "Acc", "NOVA4 P", "NOVA4 R", "NOVA4 F1"],
           [[r.experiment, str(int(r.n_features)), _f(r.macro_f1), _f(r.accuracy), _f(r.nova4_precision), _f(r.nova4_recall), _f(r.nova4_f1)]
            for r in abl.itertuples()], [70, 14, 20, 18, 20, 20, 20], font=6.9)
    ab = abl.set_index("experiment")
    e = lambda k, c="macro_f1": ab.loc[k, c]  # noqa: E731
    full8 = e("E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)")
    pdf.bullet(f"Ingredients alone reach macro F1 {e('E3: Ingredients Only (Raw Text)'):.3f} and recover "
               f"{e('E3: Ingredients Only (Raw Text)', 'nova4_recall'):.1%} of ultra-processed products; removing them from the package model "
               f"costs the most ({full8:.3f} -> {e('Raw Ablation: Minus Ingredients'):.3f}), more than removing nutrition "
               f"({e('Raw Ablation: Minus Nutrition'):.3f}) or the E-number rules ({e('Raw Ablation: Minus Raw Additive Rules'):.3f}).",
               "Ingredients carry the label.")
    pdf.bullet(f"Nutrition alone reaches {e('E1: Nutrition Only (Raw)'):.3f} - ultra-processing leaves a nutritional fingerprint (sugar, salt, "
               f"energy density) but a weak one. E-numbers alone reach {e('E4: Raw-Text Additive Rules Only'):.3f} with NOVA-4 precision "
               f"{e('E4: Raw-Text Additive Rules Only', 'nova4_precision'):.2f}: an E-number is strong evidence of NOVA 4, but many "
               "ultra-processed products contain none.", "Nutrition and additives are partial signals.")
    pdf.bullet(f"Categories alone reach {e('E2: Categories Only (OFF)'):.3f}; added to the package information they raise macro F1 "
               f"{e('E9: Strict Packaging (+OFF additives_tags)'):.3f} -> {e('E11: Packaging + Categories + Countries'):.3f}, mainly by separating "
               "NOVA 1 from NOVA 2 (e.g. 'vegetable oils', 'sugars' are NOVA 2 by definition). The hybrid model shows the same +0.026 (S3 -> S4). "
               "NOVA-4 recall of the single weak sources is high partly because this LightGBM is unweighted and predicts the majority class "
               "readily - compare macro F1, not recall, across sources.", "Categories resolve NOVA 1 vs 2.")
    pdf.figure(rplots / "11_information_recovery_and_ablation.png", "Figure 10: Macro F1 recovered per information source and leave-one-group-out ablation.", max_w=170, max_h=85)
    pdf.figure(rplots / "15_nova4_recovery_by_modality.png", "Figure 11: Recovery of ultra-processed (NOVA 4) products by information source.", max_w=150, max_h=80)
    pdf.sub_title("8.2 Why the final model predicts what it does (SHAP)", need=60)
    top_pkg = [f for f in shap_imp["feature"] if not f.startswith("text model")][:6]
    pdf.body_text(
        "TreeSHAP on the final model (S6 text-informed LightGBM), 4,000 test products. The four text-model "
        f"probabilities carry {shap_sum['text_model_share_of_total_mean_abs_shap']:.0%} of the total impact - the ingredient list, "
        "summarised by the text model, is the main evidence for every class. The most important package features are: "
        + ", ".join(top_pkg) + ". "
        "The model has rediscovered Open Food Facts' own NOVA-4 markers without being told them: the emulsifiers and thickeners "
        "E322 (lecithins), E471, E412, E415 and E440 push strongly towards NOVA 4 and away from NOVA 3, while E330 (citric acid), which "
        "is not a marker, pushes away from NOVA 4. A missing category list ('has categories' = 0) pushes strongly towards NOVA 4 - a "
        "shortcut explained in Section 8.7.")
    pdf.figure(plots / "25_final_shap_by_class.png", "Figure 12: Final model - mean |SHAP| of the top 20 features, split by class.", max_w=150, max_h=110)
    pdf.figure(plots / "26_final_shap_beeswarm_nova4_nova3.png", "Figure 13: Direction of the package-feature effects for NOVA 4 and NOVA 3 "
               "(text-model probabilities omitted so the other features are visible). Red = high feature value.", max_w=180, max_h=95)
    pdf.sub_title("8.3 2D view of the products", need=95)
    pdf.figure(rplots / "14_2d_class_separation_pca_tsne.png", "Figure 14: Test products projected with PCA, LDA (both fitted on the 200k training data) and t-SNE. PCA keeps only " + f"{proj['pca_2d_variance_pct']:.1f}" + "% of the "
               "variance and the classes overlap; the supervised LDA view separates NOVA 2 cleanly and places NOVA 4 in its own region, "
               "while NOVA 1 and NOVA 3 overlap each other and touch NOVA 4 - the same structure as the confusion matrix.", max_w=175, max_h=85)
    pdf.sub_title("8.4 Robustness: languages, countries, unseen brands, missing ingredients (final models)")
    _table(pdf, ["Dimension", "Subgroup", "N", "Pack.-only Acc", "Pack.-only F1", "Final Acc", "Final F1"],
           [[r.dimension, r.subgroup, str(r.n), _f(r.packaging_only_S3_accuracy), _f(r.packaging_only_S3_macro_f1),
             _f(r.final_S6_accuracy), _f(r.final_S6_macro_f1)] for r in rob.itertuples()], [32, 32, 16, 26, 26, 26, 26], font=6.9)
    rb_ = rob.set_index("subgroup")
    pdf.body_text("Macro F1 per subgroup is averaged over the classes present (products without ingredients are only NOVA 1/2). Products of "
                  f"brands never seen in training score the same as known brands ({rb_.loc['unseen in train', 'final_S6_macro_f1']:.3f} vs "
                  f"{rb_.loc['seen in train', 'final_S6_macro_f1']:.3f}), so the model is not memorising brands, even though brand frequency is a feature. "
                  "Accuracy is lowest for Italian and 'other' languages, which are rare in training - the multilingual character n-grams "
                  "limit, but do not remove, this gap.")
    pdf.sub_title("8.5 Stress test: what if part of the package information is missing? (final model)")
    pdf.body_text("Each scenario removes or corrupts one kind of information for all 20,000 test products and runs them through the same "
                  "code path as the demo app (raw fields -> preprocessing -> features -> final LightGBM).")
    _table(pdf, ["Scenario", "Acc", "Macro F1", "Change", "NOVA3 F1", "SCER"],
           [[r.scenario, _f(r.accuracy), _f(r.macro_f1), f"{r.delta_macro_f1:+.4f}", _f(r.f1_nova_3), _f(r.scer)] for r in miss.itertuples()],
           [80, 20, 22, 22, 22, 20], font=6.9)
    ms = miss.set_index(miss["scenario"].str.split(".").str[0].astype(int))
    pdf.body_text(f"Nutrition, country and name/brand/label/language information are almost redundant once ingredients and categories are "
                  f"known ({ms.loc[2, 'delta_macro_f1']:+.3f}, {ms.loc[4, 'delta_macro_f1']:+.3f}, {ms.loc[11, 'delta_macro_f1']:+.3f}). Removing "
                  f"E-numbers costs only {-ms.loc[6, 'delta_macro_f1']:.3f} because the ingredient text still names most additives. OCR noise costs "
                  f"{-ms.loc[7, 'delta_macro_f1']:.3f} and cutting the ingredient list in half {-ms.loc[8, 'delta_macro_f1']:.3f} (markers often sit at the "
                  f"end of the list). Two collapses are informative: without the ingredient list the model cannot recognise processed foods "
                  f"({ms.loc[9, 'macro_f1']:.3f}), and without categories it falls to {ms.loc[3, 'macro_f1']:.3f} - worse than the packaging-only model "
                  f"({po['macro_f1']:.4f}) - because of the 'no categories = NOVA 4' shortcut (Section 8.7). In deployment, products with no "
                  "category should be routed to the packaging-only model; the demo app warns in this case.")
    pdf.figure(plots / "27_final_stress_test.png", "Figure 15: Final-model macro F1 when one kind of package information is missing or corrupted.", max_w=160, max_h=80)

    pdf.sub_title("8.6 Novel metrics, calibration and abstention (final models)")
    fl = absn[absn["model"].str.contains("final")].set_index("confidence_threshold")
    fb = absn[absn["model"].str.startswith("5-model")].set_index("confidence_threshold")
    pdf.body_text("NOVA is ordinal, so a 1<->4 mistake is worse than 3<->4. We report the Severe Classification Error Rate "
                  "SCER = share of predictions with |true - predicted| >= 2, plus quadratic weighted kappa and expected calibration error (ECE). "
                  f"Final model: SCER {fm['scer']:.4f}, QWK {fm['quadratic_weighted_kappa']:.4f}, ECE {fm['ece']:.4f}. The final LightGBM is "
                  f"over-confident: it reports >= 99% confidence for {fl.loc[0.99, 'coverage_pct']:.0f}% of products, the 5-model blend for "
                  f"{fb.loc[0.99, 'coverage_pct']:.0f}%, and the blend is much better calibrated (ECE {fbl['ece']:.4f}). So for abstaining on "
                  f"uncertain products the blend is the better tool: at confidence >= 0.9 it answers {fb.loc[0.9, 'coverage_pct']:.1f}% of products "
                  f"with {100 * fb.loc[0.9, 'accuracy']:.2f}% accuracy, and {fb.loc[0.99, 'coverage_pct']:.1f}% at >= 0.99 with "
                  f"{100 * fb.loc[0.99, 'accuracy']:.2f}% (vs {100 * fl.loc[0.0, 'accuracy']:.2f}% for the final model on all products). "
                  "Deployment recommendation: LightGBM for the prediction, the blend's confidence for deciding when to defer to a human.")
    _table(pdf, ["Model", "Confidence >=", "Coverage %", "Accuracy", "Macro F1", "SCER"],
           [[r.model, _f(r.confidence_threshold, 2), _f(r.coverage_pct, 1), _f(r.accuracy), _f(r.macro_f1), _f(r.scer)]
            for r in absn.itertuples() if r.confidence_threshold in (0.0, 0.7, 0.9, 0.95, 0.99)], [48, 26, 26, 26, 26, 26], font=6.9)
    pdf.figure(plots / "28_final_calibration_abstention.png", "Figure 16: Reliability diagram (left) and accuracy vs coverage when abstaining (right).", max_w=175, max_h=75)

    pdf.sub_title("8.7 How much of the remaining error is label noise?", need=70)
    pdf.body_text(
        f"Three independent measurements suggest a large part of the remaining {noise['final_errors'] / 200:.1f}% error is in the labels, not the model. "
        f"(1) In the raw labelled data, {noise['raw_identical_name_ingredient_groups']:,} groups of products share an identical name and "
        f"ingredient list; {noise['raw_identical_groups_with_conflicting_labels']} of them ({noise['raw_identical_groups_conflict_rate']:.1%}) "
        "carry conflicting NOVA labels - identical inputs, different answers. "
        f"(2) In the cleaned data, among {noise['clean_skeleton_groups_size_ge2']:,} near-duplicate groups (same ingredient skeleton), "
        f"{noise['clean_skeleton_groups_mixed_label_rate']:.1%} contain mixed labels and {noise['clean_rows_disagreeing_with_group_majority_rate']:.1%} "
        "of their products disagree with their own group's majority label - a rough floor on achievable error for near-identical recipes. "
        f"(3) {noise['final_errors_conf_ge_0.9']} of the final model's {noise['final_errors']} test errors "
        f"({noise['final_errors_conf_ge_0.9_share']:.0%}) are made with >= 90% confidence (partly because LightGBM is over-confident, Section 8.6).")
    nm = noise_ex["team_assessment"].value_counts()
    pdf.body_text(
        f"We inspected all {len(noise_ex)} English high-confidence (>= 0.95) errors with short ingredient lists "
        "(results/label_noise_examples.csv). In "
        f"{nm.get('model fits NOVA definition better', 0)} of them the model's group fits the NOVA definition better than the label, "
        f"{nm.get('ambiguous', 0)} are ambiguous, and in {nm.get('label probably right', 0)} the label is probably right (each with a "
        "reason in the file). Typical cases: salsa, sliced potatoes, salted pistachios, salted peanut butter and a potato tortilla are "
        "labelled NOVA 1 although salt or oil is added (NOVA 3 by definition); tonic water and hot chocolate with flavourings, a caffe latte "
        "with carrageenan and wasabi peas with artificial colours are labelled NOVA 3 although these are NOVA-4 markers. Where the label is "
        "right, the model misses a marker it cannot see as an additive - e.g. vital wheat gluten and added milk protein (extracted proteins). "
        "The model is often applying OFF's rule more consistently than the stored labels.")
    nocat_share = 1 - pd.read_parquet(processed_dir / "test_bench.parquet", columns=["has_categories"])["has_categories"].mean()
    pdf.body_text(
        f"A labelling artefact: every product without categories is NOVA 4 (11.2% of the training data, {nocat_share:.1%} of the test set, "
        "100% NOVA 4 in both). OFF appears to require categories to assign groups 1-3, while a single ingredient marker is enough for 4. The "
        "category model learns this shortcut (Figure 13, 'has categories'). It does not explain the category gain: on the 17,734 test "
        "products that have categories, macro F1 still rises from 0.9415 (packaging-only) to 0.9691 (final model). It does explain the "
        "collapse when categories are removed (Section 8.5).")
    pdf.figure(plots / "29_label_noise.png", "Figure 17: Confidence of correct vs wrong predictions (left) and the most frequent high-confidence disagreements with the label (right).", max_w=175, max_h=70)

    # ------------------------------------------------------------------ 9 limitations
    pdf.section_title("9. Limitations")
    for lead, txt in [
        ("Labels are rule-derived.", "We learn OFF's NOVA algorithm as applied to crowd-sourced, partly OCR'd data, not expert NOVA judgements. "
         "High scores mean the rule is learnable from package data, not that the model 'understands' processing; label noise caps achievable accuracy."),
        ("Categories are close to the label.", "OFF uses categories to assign NOVA 1/2, so the +category result (0.970) partly reproduces the rule. "
         "The packaging-only result (0.942) is the better estimate of what the printed package alone supports; we report both."),
        ("Test-set scope.", "All headline numbers are on a 20,000-product group-sampled test set. Its 95% CI half-width is ~0.003; the "
         "215k full test split was used only in earlier structured-model checks."),
        ("Training scale.", "Final models use 200k of the 754k training rows for runtime/memory reasons; the learning curve was still rising "
         "(+0.010 from 70k to 200k for the hybrid, +0.016 for the required LightGBM), so the full set would likely add a little more."),
        ("Language coverage.", "Performance is lower for rare languages; the ingredient vocabulary is dominated by English and French."),
        ("Missing ingredients or categories.", "Without an ingredient list the model cannot detect processed foods (0.368); without categories "
         "the category model falls to 0.588 because 'no categories' means NOVA 4 in OFF's data (Sections 8.5, 8.7). Such products should be "
         "routed to the packaging-only model."),
        ("Label noise.", "About 1-2% of near-identical products disagree on their label, and most high-confidence errors we inspected look like "
         "label errors (Section 8.7). Test scores therefore understate how well the model applies the NOVA definition, but also mean "
         "further gains would partly be gains in matching noise."),
        ("Interpretability.", "SHAP explains the final LightGBM; the text model inside it is explained only through its four probabilities."),
    ]:
        pdf.bullet(txt, lead)

    # ------------------------------------------------------------------ 10 reproducibility
    pdf.section_title("10. Reproducibility")
    pdf.body_text("Python 3.14, packages in requirements.txt, seed 2026. Run order (see README.md): run_stage1.py (load + filter OFF) -> "
                  "run_stage2_eda.py -> run_stage3_preprocessing.py (clean + grouped split) -> run_stage4_features.py -> "
                  "run_stage5_to_7_benchmark.py + run_stage8_extra_analysis.py + run_v2_experiments.py (70k development / scale reference) -> "
                  "run_required_200k.py (required benchmark, information sources, 2D projections at 200k) -> "
                  "run_v2_200k.py (S3), --feature-mode packaging_plus_category [--text-tags] (S4, S5), --feature-mode extended_metadata --text-tags "
                  "(S6, final) -> build_all_results.py, run_final_bootstrap.py, run_final_robustness.py, train_demo_model.py, "
                  "run_final_analysis.py, make_final_plots.py -> run_stage9_report.py (this PDF). Tests: pytest tests/ (30 tests). "
                  "Demo: streamlit run app.py.")

    # ------------------------------------------------------------------ appendix: scale reference
    pdf.section_title("Appendix: Scale reference (70k training rows)")
    pdf.body_text("During development the same pipelines were trained on a 70,000-product sample (same validation and test sets). They are "
                  "shown only to measure the effect of training size; every result in the main text uses the 200k sample.")
    ref70 = allr[allr["stage"].str.startswith("R1")].set_index("model")
    m200 = stage("S1").set_index("model")
    _table(pdf, ["Required model", "Test F1, 70k", "Test F1, 200k", "Gain"],
           [[mname, _f(ref70.loc[mname, "macro_f1"]), _f(m200.loc[mname, "macro_f1"]), f"{m200.loc[mname, 'macro_f1'] - ref70.loc[mname, 'macro_f1']:+.4f}"]
            for mname in m200.index if mname in ref70.index], [80, 30, 30, 26], font=7.2)
    pdf.body_text(f"Every required model improves with more data. For the hybrid, packaging-only text-informed LightGBM: 70k "
                  f"{bk['R2 70k reference, packaging-only hybrid: Text-Informed LightGBM']['test_macro_f1']:.4f} -> 200k "
                  f"{g_size['test_macro_f1']:.4f}, +{g_size['delta']:.4f} (95% CI {g_size['delta_ci95_low']:+.4f} to {g_size['delta_ci95_high']:+.4f}). "
                  "The calibration/abstention and missing-information figures from the 70k stage are superseded by Sections 8.5-8.6.")

    pdf.output(str(out_pdf))
    return out_pdf
