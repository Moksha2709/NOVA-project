"""Stage 9 (Audited & Corrected): Generate Final_Report.pdf from verified pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from PIL import Image

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


class ProjectReportPDF(FPDF):
    """Styled PDF report with header and page-number footer."""

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.set_x(self.l_margin)
        self.cell(self.epw, 6, "ML Project (Audited): How Processed Is This Food? (NOVA Group Prediction)", align="L")
        self.ln(7)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.set_x(self.l_margin)
        self.cell(self.epw, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str) -> None:
        if self.get_y() > self.h - 32:
            self.add_page()
        self.ln(3)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(29, 53, 87)
        self.cell(self.epw, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(42, 157, 143)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def sub_title(self, title: str) -> None:
        if self.get_y() > self.h - 26:
            self.add_page()
        self.ln(1.5)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(38, 70, 83)
        self.cell(self.epw, 6.5, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 30, 30)
        self.multi_cell(self.epw, 5.2, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def bullet(self, text: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 30, 30)
        self.multi_cell(self.epw, 5.0, f"  - {text}", new_x="LMARGIN", new_y="NEXT")

    def add_image_fit(self, img_path: Path, caption: str, max_w: float = 175.0, max_h: float = 108.0) -> None:
        if not img_path.exists():
            return
        with Image.open(img_path) as im:
            px_w, px_h = im.size
        aspect = px_h / max(px_w, 1)
        draw_w = min(max_w, self.epw)
        draw_h = draw_w * aspect
        if draw_h > max_h:
            draw_h = max_h
            draw_w = draw_h / max(aspect, 1e-6)
        if self.get_y() + draw_h + 14 > self.h - 18:
            self.add_page()
        x = (self.w - draw_w) / 2
        self.image(str(img_path), x=x, w=draw_w, h=draw_h)
        self.ln(1.5)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(90, 90, 90)
        self.multi_cell(self.epw, 4.5, caption, align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(3)


def _draw_table(pdf: ProjectReportPDF, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 7.8)
    pdf.set_fill_color(38, 70, 83)
    pdf.set_text_color(255, 255, 255)
    for h, w in zip(headers, col_widths):
        pdf.cell(w, 6.2, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(20, 20, 20)
    for r_idx, row in enumerate(rows):
        if pdf.get_y() > pdf.h - 22:
            pdf.add_page()
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 7.8)
            pdf.set_fill_color(38, 70, 83)
            pdf.set_text_color(255, 255, 255)
            for h, w in zip(headers, col_widths):
                pdf.cell(w, 6.2, h, border=1, align="C", fill=True)
            pdf.ln()
            pdf.set_font("Helvetica", "", 7.5)
            pdf.set_text_color(20, 20, 20)
        pdf.set_x(pdf.l_margin)
        fill = r_idx % 2 == 1
        pdf.set_fill_color(242, 245, 248)
        for idx, (val, w) in enumerate(zip(row, col_widths)):
            align = "L" if idx == 0 else "R"
            pdf.cell(w, 5.6, val[:44], border=1, align=align, fill=fill)
        pdf.ln()
    pdf.ln(3)


def build_final_report(
    out_pdf: Path = Path("Final_Report.pdf"),
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Assemble and render audited Final_Report.pdf from verified JSON/CSV/PNG artifacts."""
    with open(processed_dir / "stage1_summary.json", "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(processed_dir / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(processed_dir / "stage3_preprocessing_summary.json", "r", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(processed_dir / "stage4_feature_summary.json", "r", encoding="utf-8") as f:
        s4 = json.load(f)
    with open(results_dir / "tuning_details.json", "r", encoding="utf-8") as f:
        tune = json.load(f)
    with open(results_dir / "error_analysis_summary.json", "r", encoding="utf-8") as f:
        err = json.load(f)
    with open(results_dir / "best_model" / "best_model_metadata.json", "r", encoding="utf-8") as f:
        best_meta = json.load(f)

    metrics_full_df = pd.read_csv(results_dir / "metrics_with_full_scale.csv")
    regime_df = pd.read_csv(results_dir / "regime_comparison.csv")
    imbalance_df = pd.read_csv(results_dir / "imbalance_comparison.csv")
    old_vs_new_df = pd.read_csv(results_dir / "old_vs_corrected_comparison.csv")
    ablation_df = pd.read_csv(results_dir / "ablation_results.csv")
    robust_df = pd.read_csv(results_dir / "robustness_subgroups.csv")

    plots_dir = results_dir / "plots"
    cm_dir = results_dir / "confusion_matrices"

    pdf = ProjectReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)

    # Page 1: Cover & Executive Summary
    pdf.add_page()
    pdf.set_fill_color(29, 53, 87)
    pdf.rect(0, 0, 210, 46, style="F")
    pdf.set_y(12)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, "How Processed Is This Food?", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11.5)
    pdf.cell(0, 7, "Audited Multi-Class Prediction of NOVA Food Processing Groups from Packaging", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.cell(0, 6, "Open Food Facts Product Database (4.81M Products / 1.08M Clean Labelled Products)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(52)

    pdf.section_title("1. Executive Summary, Provenance & Scientific Audit")
    pdf.body_text(
        "This project predicts a packaged food product's NOVA processing group (1: unprocessed/minimally processed, "
        "2: processed culinary ingredients, 3: processed foods, 4: ultra-processed foods). Following a comprehensive "
        "scientific audit (AUDIT_REPORT.md), we eliminated cross-validation preprocessing leakage, HTML markup leakage "
        "(<span class='allergen'>), Open Food Facts internal parser flags (with_sweeteners, known_ingredients_ratio), "
        "en:nutriscore tags, and contradictory duplicate labels, and separated Strict Packaging-Only features (195 features: "
        "nutrition, HTML-cleaned ingredients, additive signals) from Extended Metadata (345 features)."
    )
    pdf.bullet(
        f"Primary Defensible Result (Strict Packaging-Only, fold-wise CV, 70/10/20 split): "
        f"{best_meta['best_benchmark_model']} achieves Macro F1 = {best_meta['best_benchmark_macro_f1']:.4f}, "
        f"Accuracy = {best_meta['best_benchmark_accuracy']:.4f}, Brier = {best_meta['best_benchmark_brier_score']:.4f} "
        f"(and Macro F1 = {best_meta['full_scale_strict_macro_f1']:.4f} / Accuracy = {best_meta['full_scale_strict_accuracy']:.4f} "
        f"on the full 754k/215k split)."
    )
    pdf.bullet(
        f"Clean Extended Metadata Comparison: Macro F1 = {best_meta['extended_benchmark_macro_f1']:.4f} (20k test) and "
        f"Macro F1 = {best_meta['full_scale_extended_macro_f1']:.4f} (full 215k test)."
    )
    pdf.bullet("Source: Open Food Facts Product Database on Hugging Face (openfoodfacts/product-database, food.parquet).")
    pdf.bullet("URL: https://huggingface.co/datasets/openfoodfacts/product-database/ resolve/main/food.parquet?download=true")
    pdf.bullet("Download Date: 2026-11-28 | Size: 7.72 GB (7,716,177,869 bytes) | License: Open Database License (ODbL).")
    pdf.bullet(f"Raw Coverage: {s1['total_rows']:,} rows across {s1['num_columns']} columns; {s1['valid_nova_rows']:,} (23.3%) carry valid NOVA 1-4 labels.")

    pdf.sub_title("1.1 Impact of Audit Corrections (Pre-Audit vs Corrected Results)")
    oc_headers = ["Pipeline Version", "Model", "Acc", "MacroF1", "Key Methodological Difference"]
    oc_widths = [58, 18, 16, 17, 73]
    oc_rows = [
        [str(r["version"]), str(r["model"]), f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", str(r["notes"])]
        for _, r in old_vs_new_df.iterrows()
    ]
    _draw_table(pdf, oc_headers, oc_rows, oc_widths)

    # Section 2: EDA
    pdf.section_title("2. Exploratory Data Analysis & Label Reliability")
    pdf.bullet(
        f"Class Imbalance: NOVA 1 = {eda['nova_counts']['1']:,} ({eda['nova_pct']['1']}%), "
        f"NOVA 2 = {eda['nova_counts']['2']:,} ({eda['nova_pct']['2']}%), "
        f"NOVA 3 = {eda['nova_counts']['3']:,} ({eda['nova_pct']['3']}%), "
        f"NOVA 4 = {eda['nova_counts']['4']:,} ({eda['nova_pct']['4']}%)."
    )
    pdf.bullet(
        f"Informative Missingness Bias: ingredients_text is missing in {eda['missing_by_nova_pct']['missing_ingredients_text']['2']}% "
        f"of NOVA 2 products vs 4.91% of NOVA 1 and 0.00% of NOVA 3/4. Evaluating on the Complete-Ingredients subgroup "
        f"(has_ingredients_text=1) yields Strict Macro F1 = {best_meta['complete_ingredients_subgroup_macro_f1']:.4f}, "
        "quantifying true text-based performance without the missing-ingredients NOVA-2 shortcut."
    )
    pdf.bullet(
        f"Label Reliability Diagnostics: {eda['label_reliability_diagnostics']['nova1_with_additives_gt_0']:,} NOVA 1 rows list >0 additives, "
        f"while {eda['label_reliability_diagnostics']['nova4_with_additives_eq_0']:,} NOVA 4 rows list 0 E-number additives. "
        "Labels mix crowd-sourced edits with Open Food Facts parser rules."
    )

    pdf.add_image_fit(plots_dir / "01_nova_class_distribution.png", "Figure 1: NOVA class distribution across 1,120,043 labelled products.", max_w=135)
    pdf.add_image_fit(plots_dir / "03_missing_by_nova.png", "Figure 2: Missingness rates across modalities conditioned on NOVA group.", max_w=145)
    pdf.add_image_fit(plots_dir / "04_nutrition_by_nova.png", "Figure 3: Nutritional distributions per 100g across NOVA groups 1-4.", max_w=165)

    # Section 3 & 4: Cleaning, Splitting & Feature Regimes
    pdf.add_page()
    pdf.section_title("3. Audited Cleaning, Deduplication & 70/10/20 Group Split")
    pdf.bullet(f"Barcode & Clone Deduplication: Removed 21 duplicate barcodes, quarantined {s3['contradictory_clone_rows_removed']:,} contradictory (name, ingredients) rows carrying conflicting NOVA labels, and deduplicated {s3['consistent_clones_removed']:,} consistent clones -> {s3['after_clone_dedup']:,} clean records.")
    pdf.bullet("HTML & Leakage Removal: Stripped HTML tags (<span class='allergen'>) and entities from text; dropped 7 DB/parser-oracle columns (known_ingredients_n, unknown_ingredients_n, ingredients_from_palm_oil_n, with_sweeteners, with_non_nutritive_sweeteners, popularity_key, scans_n), plus all nova_*, nutriscore_*, ecoscore_*, states_tags, misc_tags.")
    pdf.bullet("Nutrition Consistency: Set <0 or >100g/100g, >900 kcal/100g (10,803 rows), sugars > carbs + 0.5 (1,515 rows), and sat_fat > fat + 0.5 (913 rows) to NaN before train-only median imputation.")
    pdf.bullet(
        f"Balanced Recipe+Brand Grouping & 70/10/20 Split: Grouped multi-ingredient recipes (>=20 chars) by formula hash and short/empty recipes by (name, brand) hash ({s3['total_groups']:,} groups, p99=3.0). "
        f"10-fold StratifiedGroupKFold yielded {s3['train_full_rows']:,} train (70%) / {s3['val_full_rows']:,} val (10%) / {s3['test_full_rows']:,} test (20%) with 0 shared barcodes or groups; group-sampled benchmark splits contain 70,001 / 10,000 / 19,999 rows."
    )

    pdf.section_title("4. Feature Regimes & Fold-Wise Cross-Validation")
    pdf.bullet(f"Strict Packaging ({s4['modes']['strict_packaging']['n_features']} features): Nutrition (20, non-redundant) + Additives (35, no sweetener oracles) + Raw HTML-cleaned Ingredients (140, multilingual keywords + stopword-filtered TF-IDF).")
    pdf.bullet(f"Packaging + Category ({s4['modes']['packaging_plus_category']['n_features']} features): Adds clean categories (62, no en:undefined or freq shortcuts) and countries (22).")
    pdf.bullet(f"Extended Metadata ({s4['modes']['extended_metadata']['n_features']} features): Adds product name, brand frequency, language, and non-nutriscore labels (66).")
    pdf.bullet("Fold-Wise CV Protocol: All hyperparameter tuning ran inside 3-fold StratifiedGroupKFold where PackagingFeatureExtractor was fitted strictly on each fold's training rows.")

    pca_a = tune["pca_analysis"]
    pdf.bullet(
        f"PCA Explained Variance (195 strict features): {pca_a['n_components_80pct']} PCs capture 80%, "
        f"{pca_a['n_components_90pct']} PCs capture 90%, and {pca_a['n_components_95pct']} PCs capture 95% variance."
    )
    pdf.add_image_fit(plots_dir / "09_pca_explained_variance.png", "Figure 4: PCA cumulative explained variance across 195 strict packaging features.", max_w=145)

    # Section 5: Benchmark Results
    pdf.add_page()
    pdf.section_title("5. Audited Benchmark Results (Strict Packaging Primary + Full Scale)")
    headers = ["Model", "Acc", "MacroF1", "W-F1", "AUC", "Brier", "Train(s)", "Inf(s)"]
    widths = [58, 16, 17, 16, 16, 16, 17, 16]
    rows = []
    for _, r in metrics_full_df.iterrows():
        rows.append([
            str(r["model"]),
            f"{r['accuracy']:.4f}",
            f"{r['macro_f1']:.4f}",
            f"{r['weighted_f1']:.4f}",
            f"{r['roc_auc_ovr_macro']:.4f}",
            f"{r['brier_score']:.4f}",
            f"{r['train_time_sec']:.2f}",
            f"{r['inference_time_sec']:.3f}",
        ])
    _draw_table(pdf, headers, rows, widths)

    pdf.sub_title("5.1 Strict Packaging vs Packaging+Category vs Extended Metadata")
    rg_headers = ["Model (Feature Regime)", "Acc", "MacroF1", "NOVA1 F1", "NOVA2 F1", "NOVA3 F1", "NOVA4 F1"]
    rg_widths = [64, 18, 19, 19, 19, 19, 19]
    rg_rows = [
        [str(r["model"]), f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", f"{r['f1_nova_1']:.4f}", f"{r['f1_nova_2']:.4f}", f"{r['f1_nova_3']:.4f}", f"{r['f1_nova_4']:.4f}"]
        for _, r in regime_df.iterrows()
    ]
    _draw_table(pdf, rg_headers, rg_rows, rg_widths)

    pdf.sub_title("5.2 Class Imbalance Strategy Comparison (Evaluated on 10k Validation Split)")
    im_headers = ["Strategy (LightGBM, Strict Packaging)", "Acc", "MacroF1", "NOVA1 F1", "NOVA2 F1", "NOVA3 F1", "NOVA4 F1"]
    im_rows = [
        [str(r["model"]), f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", f"{r['f1_nova_1']:.4f}", f"{r['f1_nova_2']:.4f}", f"{r['f1_nova_3']:.4f}", f"{r['f1_nova_4']:.4f}"]
        for _, r in imbalance_df.iterrows()
    ]
    _draw_table(pdf, im_headers, im_rows, rg_widths)

    pdf.add_image_fit(plots_dir / "10_model_benchmark_comparison.png", "Figure 5: Strict packaging model benchmark ranked by Macro F1.", max_w=155)
    pdf.add_image_fit(plots_dir / "16_roc_pr_curves.png", "Figure 6: Macro-averaged OVR ROC curves and NOVA-4 Precision-Recall curves.", max_w=160)
    pdf.add_image_fit(plots_dir / "17_calibration_confidence.png", "Figure 7: Probability calibration (reliability) and confidence distribution.", max_w=160)
    pdf.add_image_fit(cm_dir / "best_model_full_1m_cm.png", "Figure 8: Full-scale (215,451 test rows) confusion matrix for strict_packaging LightGBM.", max_w=125)

    # Section 6: Extra Analysis, Robustness & Error Analysis
    pdf.add_page()
    pdf.section_title("6. Extra Analysis: Modality Recovery, SHAP, Robustness & Errors")
    ab_headers = ["Experiment", "Feats", "Acc", "MacroF1", "NOVA4 P", "NOVA4 R", "NOVA4 F1"]
    ab_widths = [68, 15, 19, 20, 20, 20, 20]
    ab_rows = [
        [str(r["experiment"]), str(int(r["n_features"])), f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", f"{r['nova4_precision']:.4f}", f"{r['nova4_recall']:.4f}", f"{r['nova4_f1']:.4f}"]
        for _, r in ablation_df.iterrows()
    ]
    _draw_table(pdf, ab_headers, ab_rows, ab_widths)

    pdf.add_image_fit(plots_dir / "11_information_recovery_and_ablation.png", "Figure 9: Modality recovery and strict packaging leave-one-group-out ablation.", max_w=172)
    pdf.add_image_fit(plots_dir / "13_shap_summary_by_class.png", "Figure 10: SHAP mean |impact| across NOVA 1-4 on strict packaging features.", max_w=150)
    pdf.add_image_fit(plots_dir / "13b_shap_nova4_beeswarm.png", "Figure 11: Directional SHAP beeswarm plot for NOVA 4 (strict packaging).", max_w=150)
    pdf.add_image_fit(plots_dir / "14_2d_class_separation_pca_tsne.png", "Figure 12: Leak-free 2D PCA and t-SNE projections of test set (fitted on train).", max_w=168)

    pdf.sub_title("6.1 Generalization & Subgroup Robustness (Languages, Countries, Unseen Brands)")
    acc_col = "raw_text_accuracy" if "raw_text_accuracy" in robust_df.columns else "strict_accuracy"
    f1_col = "raw_text_macro_f1" if "raw_text_macro_f1" in robust_df.columns else "strict_macro_f1"
    acc_header = "Raw Acc" if "raw_text_accuracy" in robust_df.columns else "Strict Acc"
    f1_header = "Raw MF1" if "raw_text_macro_f1" in robust_df.columns else "Strict MF1"

    rb_headers = ["Dimension", "Subgroup", "N", acc_header, f1_header, "Ext Acc", "Ext MF1"]
    rb_widths = [36, 46, 18, 20, 20, 20, 20]
    rb_rows = [
        [str(r["dimension"]), str(r["subgroup"]), str(int(r["n_samples"])), f"{r[acc_col]:.4f}", f"{r[f1_col]:.4f}", f"{r['extended_accuracy']:.4f}", f"{r['extended_macro_f1']:.4f}"]
        for _, r in robust_df.iterrows()
    ]
    _draw_table(pdf, rb_headers, rb_rows, rb_widths)

    pdf.section_title("7. Error Analysis, Limitations & Conclusions")
    pdf.body_text(
        f"Under strict packaging features, {err['best_model']} made {err['total_errors']:,} errors across {err['total_test_samples']:,} "
        f"test products ({err['error_rate_pct']}% error rate). Mean predicted confidence was {err['mean_confidence_correct']:.3f} on correct "
        f"predictions vs {err['mean_confidence_errors']:.3f} on errors. Top confusion pairs: "
        + ", ".join([f"true {p['true']} -> pred {p['pred']} ({p['count']})" for p in err["top_confusion_pairs"][:4]])
        + "."
    )
    pdf.bullet("NOVA 3 vs NOVA 4 Boundary: Remains the dominant confusion mode when ultra-processed products lack E-number tags (e.g., industrial starches, flavourings, protein isolates) or contain OCR errors.")
    pdf.bullet("Missing-Ingredients Selection Bias: 70.98% of NOVA 2 lacks ingredients_text vs 0% of NOVA 3/4; evaluating on Complete-Ingredients products reduces strict Macro F1 from 0.9113 to 0.8892.")
    pdf.bullet("Category vs Brand Effects: Adding clean food categories & countries raises Macro F1 from 0.9113 to 0.9463 primarily by resolving unlabelled NOVA 1/2 products, whereas brand/product-name metadata adds no further gain.")

    pdf.output(str(out_pdf))
    return out_pdf
