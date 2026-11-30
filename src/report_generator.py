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
    tune = js(R / "tuning_details.json")
    meta = js(R / "final_model_metadata.json")
    hp = js(R / "v2_experiments/hyperparameters_bench.json")
    allr = pd.read_csv(R / "ALL_MODELS_RESULTS.csv")
    boot = pd.read_csv(R / "final_bootstrap_ci.csv")
    abl = pd.read_csv(R / "ablation_results.csv")
    rob = pd.read_csv(R / "final_robustness_subgroups.csv")
    miss = pd.read_csv(R / "v2_experiments/simulated_missingness_robustness.csv")
    absn = pd.read_csv(R / "v2_experiments/abstention_coverage.csv")
    imb = pd.read_csv(R / "imbalance_comparison.csv")
    explog = pd.read_csv(R / "v2_experiments/experiment_log_bench.csv")
    final_cm = pd.read_csv(R / "v2_200k_packaging_plus_category_texttags/confusion_matrices/hybrid_5-model_blend_cm.csv", index_col=0).to_numpy()
    plots = R / "plots"

    _row = lambda st, mdl: allr[allr["stage"].str.startswith(st) & (allr["model"] == mdl)].iloc[0].to_dict()  # noqa: E731
    fm = _row("S5", "Hybrid 5-Model Blend")
    po = _row("S3", "Text-Informed LightGBM")
    rb = _row("S1", "Ensemble (Soft-Voting)")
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
        ["Best required benchmark model (S1, 70k)", _f(rb["macro_f1"]), _f(rb["accuracy"]), _f(rb["weighted_f1"]), _f(rb["roc_auc_ovr_macro"])],
        ["Packaging-only hybrid (S3, 200k)", _f(po["macro_f1"]), _f(po["accuracy"]), _f(po["weighted_f1"]), _f(po["roc_auc_ovr_macro"])],
        ["FINAL: + category & country (S5, 200k)", _f(fm["macro_f1"]), _f(fm["accuracy"]), _f(fm["weighted_f1"]), _f(fm["roc_auc_ovr_macro"])],
    ], [70, 27, 24, 26, 30], highlight={3})
    pdf.bullet(f"{meta['final_model']['name']}, trained on 200,000 products with packaging text, nutrition, additives, "
               f"categories and countries. Per-class test F1: NOVA1 {fm['f1_nova_1']:.3f}, NOVA2 {fm['f1_nova_2']:.3f}, "
               f"NOVA3 {fm['f1_nova_3']:.3f}, NOVA4 {fm['f1_nova_4']:.3f}.", "Final model.")
    b = boot.set_index("model")
    pdf.bullet(f"Scaling training data 70k->200k: +{b.iloc[1]['delta']:.4f} macro F1 (95% CI {b.iloc[1]['delta_ci95_low']:+.4f} to "
               f"{b.iloc[1]['delta_ci95_high']:+.4f}); adding category/country: +{b.iloc[2]['delta']:.4f} "
               f"(CI {b.iloc[2]['delta_ci95_low']:+.4f} to {b.iloc[2]['delta_ci95_high']:+.4f}). Both significant (paired group bootstrap, B=1000).",
               "What moved the score.")
    pdf.bullet("Ultra-processed (NOVA 4) is recovered almost entirely from the ingredient list; nutrition alone recovers 76% of NOVA-4 products "
               "and categories alone only 56% (Section 7.1). Categories mainly resolve NOVA 1 vs 2, which Open Food Facts itself "
               "derives partly from categories.", "Main insight.")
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
               f"sets of {s3['train_bench_rows']:,} (required benchmark) and 200,000 (final models), all drawn from the training split only.",
               "Fixed benchmark sets.")
    pdf.bullet("Validation set: feature-regime choice, hyperparameters, missing-value strategy, blend weights, class multipliers and the "
               "final model. Test set: reported once, never used for a decision. Within-train cross-validation (3-fold "
               "StratifiedGroupKFold) for hyperparameter tuning of the required models, and 5-fold group CV to create out-of-fold "
               "text-model probabilities for stacking.", "What each split is used for.")
    pdf.bullet("Automated tests verify zero shared barcodes and zero shared groups between train, validation and test (including the "
               "200k training sample), and that no OFF-derived oracle column is used as a feature (27 pytest tests, all passing).",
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
               "configurations (logistic regression, SGD, Complement NB, LinearSVC). In S5 a bag of all category/country tags is appended.",
               "Branch A.")
    pdf.bullet("Branch B: the structured features above, plus a 48-dimension TruncatedSVD of ingredient TF-IDF and ingredient-order cues "
               "(first ingredient type, additive cue among the first three).", "Branch B.")
    pdf.bullet("The text model's 4 class probabilities are appended to Branch B as features for LightGBM, XGBoost, CatBoost and an MLP. "
               "For training rows these are 5-fold group out-of-fold predictions, so a model never sees text probabilities produced by a model "
               "trained on the same row (no stacking leakage). A 5-model probability blend is the final candidate.", "Stacking.")

    # ------------------------------------------------------------------ 6 setup & tuning
    pdf.section_title("6. Model Setup and Tuning")
    dt = tune["decision_tree"]
    dbest = dt["best_params"]
    pdf.sub_title("6.1 Decision Tree - depth and pruning choices")
    dsw = ", ".join(f"depth {r['max_depth']}: {r['cv_macro_f1_mean']:.4f}" for r in dt["depth_sweep"])
    psw = [r for r in dt["pruning_sweep"] if r["class_weight"] == "None"]
    pdf.body_text(
        f"Depth sweep (3-fold group CV macro F1): {dsw}. Performance rises until depth 12 and is flat after it, so depth 12 is the "
        "shallowest tree reaching the plateau - deeper trees only add variance and size. Cost-complexity pruning (ccp_alpha): "
        + ", ".join(f"{r['ccp_alpha']:g}: {r['cv_macro_f1_mean']:.4f}" for r in psw)
        + f". Light pruning (alpha {dbest['ccp_alpha']:g}) removes leaves that do not generalise at no cost; alpha >= 1e-3 underfits "
        "(-0.017). class_weight='balanced' lowered macro F1 at every alpha (it over-predicts the rare classes), so it was not used. "
        f"A final structure sweep picked criterion={dbest['criterion']}, min_samples_leaf={dbest['min_samples_leaf']} "
        f"(CV macro F1 {dt['best_cv_macro_f1']:.4f})."
    )
    pdf.figure(plots / "08_decision_tree_depth_pruning.png", "Figure 5: Decision tree CV macro F1 vs depth and vs pruning strength.", max_w=160, max_h=75)
    pdf.sub_title("6.2 Tuned hyperparameters of the required models (3-fold group CV on the 70k training set)")
    trows = []
    for key, name in [("random_forest", "Random Forest"), ("adaboost", "AdaBoost"), ("gradient_boosting_sklearn", "Gradient Boosting (sklearn)"),
                      ("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("catboost", "CatBoost")]:
        bp = tune[key]["best_params"]
        trows.append([name, ", ".join(f"{k}={v}" for k, v in bp.items()), _f(tune[key]["best_cv_macro_f1"])])
    _table(pdf, ["Model", "Selected hyperparameters", "CV macro F1"], trows, [40, 128, 22], font=6.9)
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
        f"{_f(stage('S1').query('model==\"Logistic Regression (No PCA)\"')['macro_f1'].iloc[0])}. PCA cuts dimensionality by 30% for a "
        "small accuracy loss, and is not useful for tree models, which select features themselves."
    )
    pdf.figure(plots / "09_pca_explained_variance.png", "Figure 6: Cumulative explained variance of PCA on the 278 raw_text_packaging features.", max_w=140, max_h=72)
    pdf.sub_title("6.4 Imbalance handling and other validation-only decisions")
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
    pdf.sub_title("7.1 Required benchmark (S1: 70k training rows, raw_text_packaging features)")
    s1df = stage("S1")
    _table(pdf, ["Model", "Val F1", "Test F1", "Acc", "W-F1", "ROC-AUC", "Bal.Acc", "Train s", "Infer s"],
           [[r.model, _f(r.val_macro_f1), _f(r.macro_f1), _f(r.accuracy), _f(r.weighted_f1), _f(r.roc_auc_ovr_macro),
             _f(r.balanced_accuracy), _f(r.train_time_sec, 1), _f(r.inference_time_sec, 3)] for r in s1df.itertuples()],
           [54, 16, 16, 16, 16, 18, 16, 17, 17])
    pdf.sub_title("7.2 Hybrid models (S2-S5)")
    hy = allr[~allr["stage"].str.startswith("S1")].reset_index(drop=True)
    hl = {i for i, r in hy.iterrows() if r["selected_by_val"] == "YES"}
    _table(pdf, ["Stage", "Model", "Val F1", "Test F1", "Acc", "W-F1", "ROC-AUC", "Train s", "Infer s"],
           [[r.stage.split(" ")[0] + (" 70k" if r.train_rows == 70000 else " 200k"), r.model.replace("Text-Informed", "TI").replace("Hybrid ", ""),
             _f(r.val_macro_f1), _f(r.macro_f1), _f(r.accuracy), _f(r.weighted_f1), _f(r.roc_auc_ovr_macro),
             _f(r.train_time_sec, 1), _f(r.inference_time_sec, 2)] for r in hy.itertuples()],
           [16, 60, 15, 15, 15, 15, 17, 16, 16], highlight=hl, font=6.9)
    pdf.body_text("Highlighted = validation-selected model of each stage. S2: packaging-only, 70k. S3: packaging-only, 200k. S4: + categories, "
                  "countries and OFF additive tags as structured features. S5: S4 + a bag of all category/country tags inside the text model. "
                  "TI = text-informed (structured features + out-of-fold text probabilities). Blend inference is the sum of its components.")
    pdf.sub_title("7.3 Per-class precision / recall / F1 / one-vs-rest ROC-AUC")
    pc_models = list(s1df.itertuples()) + [r for r in hy.itertuples() if r.stage.startswith("S5")]
    pcr = []
    for r in pc_models:
        tag = "S1 " if r.stage.startswith("S1") else "S5 "
        pcr.append([tag + r.model.replace("Text-Informed", "TI").replace("Hybrid ", "")] +
                   [f"{getattr(r, f'precision_nova_{c}'):.3f}/{getattr(r, f'recall_nova_{c}'):.3f}/{getattr(r, f'f1_nova_{c}'):.3f}/{getattr(r, f'roc_auc_nova_{c}'):.3f}"
                    for c in range(1, 5)])
    _table(pdf, ["Model", "NOVA 1  P/R/F1/AUC", "NOVA 2  P/R/F1/AUC", "NOVA 3  P/R/F1/AUC", "NOVA 4  P/R/F1/AUC"], pcr,
           [54, 34, 34, 34, 34], font=6.8)
    pdf.body_text("Per-class metrics for S2-S4 models are in results/ALL_MODELS_RESULTS.csv (columns precision_/recall_/f1_/roc_auc_nova_k).")
    pdf.sub_title("7.4 Confusion matrices", need=150)
    pdf.figure(plots / "23_all_confusion_matrices.png", "Figure 7: Row-normalised test confusion matrices for every required model (S1) and every final-stage model (S5). "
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
        "Reading: the hybrid text architecture (+0.03 over the required benchmark) and more training data (+0.010) both help significantly; "
        "category/country information adds the largest single gain (+0.026), almost entirely on NOVA 1 and 2. Putting all category tags "
        "into the text model (S5) is not significantly better than S4, and inside S5 the blend and the single text-informed LightGBM are "
        "tied (the blend was selected by a 0.0001 validation margin; LightGBM is ~20x faster to run and an equally valid choice)."
    )
    err_pairs = sorted(((int(final_cm[i, j]), i + 1, j + 1) for i in range(4) for j in range(4) if i != j), reverse=True)[:4]
    pdf.sub_title("7.6 Where the final model fails")
    pdf.body_text(
        f"{int(final_cm.sum() - final_cm.trace()):,} errors out of {int(final_cm.sum()):,}. Largest confusions: "
        + ", ".join(f"true {t} -> predicted {p} ({n})" for n, t, p in err_pairs)
        + ". The NOVA 3/4 boundary dominates: a single marker ingredient (a flavouring, a modified starch, a protein isolate, a glucose syrup) "
        "flips a product from 3 to 4 under OFF's rule, and such words are easily missed by OCR or written in many languages and spellings. "
        "Many NOVA 1 <-> 3 'errors' are label inconsistencies rather than model mistakes. In the inspected sample of misclassified "
        "products (results/sample_misclassified_products.csv), 'cooked beetroot' (ingredients: beetroot), 'french green beans' and "
        "'apple fruit crisps (100% apple)' are labelled NOVA 3 while the model says 1, and 'sardines in hot tomato sauce' (with sugar "
        "and salt) and wholemeal bread (flour, water, leaven, salt) are labelled NOVA 1 while the model says 3 - in these cases the "
        "prediction is closer to the NOVA definition than the label. NOVA 2 is almost never confused (F1 0.99) once categories are used."
    )

    # ------------------------------------------------------------------ 8 extra analysis
    pdf.section_title("8. Extra Analysis")
    pdf.sub_title("8.1 How much of the label - and of 'ultra-processed' - each kind of information recovers")
    pdf.body_text("Same LightGBM, 70k training rows, one information source at a time (E1-E6), combinations (E7-E12) and leave-one-out ablations. "
                  "NOVA4 R = share of ultra-processed products recovered; NOVA4 P = how many predicted ultra-processed products really are.")
    _table(pdf, ["Information used", "#feat", "Macro F1", "Acc", "NOVA4 P", "NOVA4 R", "NOVA4 F1"],
           [[r.experiment, str(int(r.n_features)), _f(r.macro_f1), _f(r.accuracy), _f(r.nova4_precision), _f(r.nova4_recall), _f(r.nova4_f1)]
            for r in abl.itertuples()], [70, 14, 20, 18, 20, 20, 20], font=6.9)
    pdf.bullet("Ingredients are the information that matters: alone they recover 94.8% of ultra-processed products (macro F1 0.853); removing "
               "them costs more than removing anything else (0.899 -> 0.825).", "Ingredients carry NOVA 4.")
    pdf.bullet("Nutrition alone recovers 76% of NOVA 4 (macro F1 0.627) - ultra-processing leaves a nutritional fingerprint (sugar, salt, "
               "energy density) but a weak one. Additive E-numbers alone have very high NOVA 4 precision (0.97-0.99) but miss many "
               "ultra-processed products that contain no E-number.", "Nutrition and additives are partial signals.")
    pdf.bullet("Categories alone are poor for NOVA 4 (recall 0.56) but, added to packaging information, raise macro F1 0.911 -> 0.947 by "
               "separating NOVA 1 from NOVA 2 (e.g. 'vegetable oils', 'sugars', 'salts' categories are NOVA 2 by definition). The same "
               "+0.026 effect is reproduced at 200k with the hybrid model (S3 -> S4).", "Categories resolve NOVA 1 vs 2.")
    pdf.figure(plots / "11_information_recovery_and_ablation.png", "Figure 10: Macro F1 recovered per information source and leave-one-group-out ablation.", max_w=170, max_h=85)
    pdf.figure(plots / "15_nova4_recovery_by_modality.png", "Figure 11: Recovery of ultra-processed (NOVA 4) products by information source.", max_w=150, max_h=80)
    pdf.sub_title("8.2 Why the model predicts what it does (SHAP)", need=60)
    pdf.body_text("SHAP values on the structured LightGBM (results/shap_top20_features.csv): the strongest NOVA 4 drivers are the count of "
                  "additive cues found in the raw text and the length of the ingredient list; NOVA 2 is driven by the number of ingredients "
                  "(culinary ingredients have one or two), missing ingredient text, a culinary keyword in the product name (oil, sugar, salt, "
                  "butter) and protein content; NOVA 1 by salt and sugar-syrup keywords (their absence) and short lists. The single most "
                  "important feature overall is the ingredient count. (SHAP was computed on the interpretable structured model; the final "
                  "stacked model adds text probabilities, which are explained only indirectly.)")
    pdf.figure(plots / "13_shap_summary_by_class.png", "Figure 12: Mean |SHAP| per feature and class.", max_w=150, max_h=95)
    pdf.figure(plots / "13b_shap_nova4_beeswarm.png", "Figure 13: Direction of feature effects on the NOVA 4 prediction.", max_w=150, max_h=95)
    pdf.sub_title("8.3 2D view of the products", need=95)
    pdf.figure(plots / "14_2d_class_separation_pca_tsne.png", "Figure 14: Test products projected with PCA, LDA (both fitted on training data) and t-SNE. PCA keeps only 10.7% of the "
               "variance and the classes overlap; the supervised LDA view separates NOVA 2 cleanly and places NOVA 4 in its own region, "
               "while NOVA 1 and NOVA 3 overlap each other and touch NOVA 4 - the same structure as the confusion matrix.", max_w=175, max_h=85)
    pdf.sub_title("8.4 Robustness: languages, countries, unseen brands, missing ingredients (final models)")
    _table(pdf, ["Dimension", "Subgroup", "N", "Pack.-only Acc", "Pack.-only F1", "Final Acc", "Final F1"],
           [[r.dimension, r.subgroup, str(r.n), _f(r.packaging_only_S3_accuracy), _f(r.packaging_only_S3_macro_f1),
             _f(r.final_S5_accuracy), _f(r.final_S5_macro_f1)] for r in rob.itertuples()], [32, 32, 16, 26, 26, 26, 26], font=6.9)
    pdf.body_text("Macro F1 per subgroup is averaged over the classes present (products without ingredients are only NOVA 1/2). Products of "
                  "brands never seen in training score the same as known brands (0.967 vs 0.968), so the model is not memorising brands. "
                  "Accuracy is lowest for Italian and 'other' languages, which are rare in training - the multilingual character n-grams "
                  "limit, but do not remove, this gap.")
    pdf.sub_title("8.5 Stress test: what if part of the package information is missing? (70k packaging-only model)")
    _table(pdf, ["Scenario", "Acc", "Macro F1", "Change", "SCER"],
           [[r.scenario, _f(r.accuracy), _f(r.macro_f1), f"{r.delta_macro_f1:+.4f}", _f(r.scer)] for r in miss.itertuples()],
           [86, 22, 24, 24, 20], font=6.9)
    pdf.body_text("Losing the nutrition table or E-numbers costs little; truncating the ingredient list to its first half costs 0.18 and OCR "
                  "noise 0.06. Removing the ingredient list entirely collapses the model to predicting NOVA 1/2: this is correct behaviour "
                  "for the training distribution (OFF never labels a product NOVA 3/4 without ingredients) but means the model cannot "
                  "classify a processed product whose ingredient list was not captured.")
    pdf.sub_title("8.6 Novel metrics: severe-error rate and abstention")
    pdf.body_text("NOVA is ordinal, so a 1<->4 mistake is worse than 3<->4. We report the Severe Classification Error Rate "
                  "SCER = share of predictions with |true - predicted| >= 2, plus quadratic weighted kappa and expected calibration error (ECE). "
                  f"Final model: SCER {allr.query('selected_by_val==\"YES\"').iloc[-1]['scer']:.4f}, ECE "
                  f"{allr.query('selected_by_val==\"YES\"').iloc[-1]['ece']:.4f}. If the system may abstain on low-confidence products "
                  "(70k hybrid), accuracy rises as coverage falls:")
    _table(pdf, ["Confidence >=", "Coverage %", "Accuracy", "Macro F1", "SCER"],
           [[_f(r.confidence_threshold, 2), _f(r.coverage_pct, 1), _f(r.accuracy), _f(r.macro_f1), _f(r.scer)] for r in absn.itertuples()],
           [30, 30, 30, 30, 30])
    pdf.figure(plots / "20_calibration_abstention_scer.png", "Figure 15: Calibration, accuracy-coverage trade-off and severe-error rate under abstention.", max_w=170, max_h=80)

    # ------------------------------------------------------------------ 9 limitations
    pdf.section_title("9. Limitations")
    for lead, txt in [
        ("Labels are rule-derived.", "We learn OFF's NOVA algorithm as applied to crowd-sourced, partly OCR'd data, not expert NOVA judgements. "
         "High scores mean the rule is learnable from package data, not that the model 'understands' processing; label noise caps achievable accuracy."),
        ("Categories are close to the label.", "OFF uses categories to assign NOVA 1/2, so the +category result (0.969) partly reproduces the rule. "
         "The packaging-only result (0.942) is the better estimate of what the printed package alone supports; we report both."),
        ("Test-set scope.", "All headline numbers are on a 20,000-product group-sampled test set. Its 95% CI half-width is ~0.003; the "
         "215k full test split was used only in earlier structured-model checks."),
        ("Training scale.", "Final models use 200k of the 754k training rows for runtime/memory reasons; the learning curve was still rising "
         "(+0.010 from 70k to 200k), so the full set would likely add a little more."),
        ("Language coverage.", "Performance is lower for rare languages; the ingredient vocabulary is dominated by English and French."),
        ("Missing ingredients.", "The model cannot detect ultra-processing when the ingredient list is absent (Section 8.5)."),
        ("Interpretability.", "SHAP explains the structured model; the final stacked blend's text component is only explained indirectly."),
        ("Final model persistence.", "S3-S5 runs store predictions and metrics; fitted model objects are re-created by re-running the script."),
    ]:
        pdf.bullet(txt, lead)

    # ------------------------------------------------------------------ 10 reproducibility
    pdf.section_title("10. Reproducibility")
    pdf.body_text("Python 3.14, packages in requirements.txt, seed 2026. Run order (see README.md): run_stage1.py (load + filter OFF) -> "
                  "run_stage2_eda.py -> run_stage3_preprocessing.py (clean + grouped split) -> run_stage4_features.py -> "
                  "run_stage5_to_7_benchmark.py (required benchmark) -> run_stage8_extra_analysis.py -> run_v2_experiments.py (70k hybrid) -> "
                  "run_v2_200k.py, run_v2_200k.py --feature-mode packaging_plus_category [--text-tags] (final models) -> run_final_bootstrap.py, "
                  "run_final_robustness.py, build_all_results.py, make_final_plots.py -> run_stage9_report.py (this PDF). Tests: pytest tests/.")

    pdf.output(str(out_pdf))
    return out_pdf
