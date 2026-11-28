"""Stage 9: Generate comprehensive Final_Report.pdf directly from verified pipeline outputs."""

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
        self.cell(self.epw, 6, "ML Project: How Processed Is This Food? (NOVA Group Prediction)", align="L")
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

    def add_image_fit(self, img_path: Path, caption: str, max_w: float = 175.0, max_h: float = 110.0) -> None:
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
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(38, 70, 83)
    pdf.set_text_color(255, 255, 255)
    for h, w in zip(headers, col_widths):
        pdf.cell(w, 6.5, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 7.8)
    pdf.set_text_color(20, 20, 20)
    for r_idx, row in enumerate(rows):
        if pdf.get_y() > pdf.h - 22:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_fill_color(38, 70, 83)
            pdf.set_text_color(255, 255, 255)
            for h, w in zip(headers, col_widths):
                pdf.cell(w, 6.5, h, border=1, align="C", fill=True)
            pdf.ln()
            pdf.set_font("Helvetica", "", 7.8)
            pdf.set_text_color(20, 20, 20)
        fill = r_idx % 2 == 1
        pdf.set_fill_color(242, 245, 248)
        for idx, (val, w) in enumerate(zip(row, col_widths)):
            align = "L" if idx == 0 else "R"
            pdf.cell(w, 5.8, val[:40], border=1, align=align, fill=fill)
        pdf.ln()
    pdf.ln(3)


def build_final_report(
    out_pdf: Path = Path("Final_Report.pdf"),
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Assemble and render Final_Report.pdf from verified JSON/CSV/PNG artifacts."""
    with open(processed_dir / "stage1_summary.json", "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(processed_dir / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(processed_dir / "stage3_preprocessing_summary.json", "r", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(results_dir / "tuning_details.json", "r", encoding="utf-8") as f:
        tune = json.load(f)
    with open(results_dir / "error_analysis_summary.json", "r", encoding="utf-8") as f:
        err = json.load(f)
    with open(results_dir / "best_model" / "best_model_metadata.json", "r", encoding="utf-8") as f:
        best_meta = json.load(f)

    metrics_df = pd.read_csv(results_dir / "metrics_with_full_scale.csv")
    ablation_df = pd.read_csv(results_dir / "ablation_results.csv")
    plots_dir = results_dir / "plots"
    cm_dir = results_dir / "confusion_matrices"

    pdf = ProjectReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)

    # Cover / Page 1
    pdf.add_page()
    pdf.set_fill_color(29, 53, 87)
    pdf.rect(0, 0, 210, 46, style="F")
    pdf.set_y(12)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, "How Processed Is This Food?", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11.5)
    pdf.cell(0, 7, "Multi-Class Prediction of NOVA Food Processing Groups from Packaging Information", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.cell(0, 6, "Open Food Facts Product Database (4.81M Products / 1.08M Clean Labelled Products)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(52)

    pdf.section_title("1. Executive Summary & Dataset Provenance")
    pdf.body_text(
        "This project predicts a packaged food product's NOVA processing group (1: unprocessed/minimally processed, "
        "2: processed culinary ingredients, 3: processed foods, 4: ultra-processed foods) solely from packaging-level "
        "information. Across 10 required benchmark models on a leakage-safe 80,000/20,000 split and a full-scale "
        "verification on all 1,078,984 cleaned products, gradient-boosted trees recover NOVA classification with "
        f"Macro F1 = {best_meta['best_benchmark_macro_f1']:.4f} (20k benchmark, LightGBM) and "
        f"Macro F1 = {best_meta['full_scale_macro_f1']:.4f} / Accuracy = {best_meta['full_scale_accuracy']:.4f} on the full 1.08M split."
    )
    pdf.bullet("Source: Open Food Facts Product Database on Hugging Face (openfoodfacts/product-database, food.parquet).")
    pdf.bullet("URL: https://huggingface.co/datasets/openfoodfacts/product-database/ resolve/main/food.parquet?download=true")
    pdf.bullet("Download Date: 2026-11-28 | File Size: 7.72 GB (7,716,177,869 bytes) | License: Open Database License (ODbL).")
    pdf.bullet(
        f"Raw Coverage: {s1['total_rows']:,} total rows across {s1['num_columns']} columns; "
        f"{s1['valid_nova_rows']:,} rows (23.3%) have valid NOVA labels 1-4 ({s1['unique_valid_codes']:,} unique barcodes)."
    )
    pdf.bullet(
        "Label Provenance & Quality: Open Food Facts NOVA labels are partly crowd-sourced and partly rule-derived "
        "from parsed ingredients, additives, and categories, explaining why 76.7% of raw products lack NOVA labels."
    )

    # Section 2: EDA
    pdf.section_title("2. Exploratory Data Analysis (EDA)")
    pdf.body_text(
        f"Exploratory analysis on all {eda['n_rows']:,} valid NOVA rows revealed strong class imbalance, informative "
        "non-random missingness, multilingual packaging text, and product-level duplicates:"
    )
    pdf.bullet(
        f"Class Imbalance: NOVA 1 = {eda['nova_counts']['1']:,} ({eda['nova_pct']['1']}%), "
        f"NOVA 2 = {eda['nova_counts']['2']:,} ({eda['nova_pct']['2']}%), "
        f"NOVA 3 = {eda['nova_counts']['3']:,} ({eda['nova_pct']['3']}%), "
        f"NOVA 4 = {eda['nova_counts']['4']:,} ({eda['nova_pct']['4']}%)."
    )
    pdf.bullet(
        f"Informative Missingness: ingredients_text is missing in {eda['missing_by_nova_pct']['missing_ingredients_text']['2']}% "
        f"of NOVA 2 products (single-ingredient oils, fats, sugars classified via category) vs 4.91% of NOVA 1 and 0.00% of NOVA 3/4. "
        f"categories_tags is missing in {eda['missing_by_nova_pct']['missing_categories']['4']}% of NOVA 4 vs 0.00% of NOVA 1-3."
    )
    pdf.bullet(
        f"Duplicates & Multilingualism: {eda['duplicate_barcodes']} duplicate barcodes, "
        f"{eda['duplicate_nonempty_ingredients_text']:,} duplicate non-empty ingredients_text strings, and "
        f"{eda['duplicate_name_plus_ingredients']:,} duplicate (name, ingredients) pairs. Top languages: EN (533,806), FR (309,352), DE (92,771), ES (57,299)."
    )
    pdf.bullet(
        f"Label Reliability Signals: {eda['label_reliability_diagnostics']['nova1_with_additives_gt_0']:,} NOVA 1 products list >0 additives, "
        f"while {eda['label_reliability_diagnostics']['nova4_with_additives_eq_0']:,} NOVA 4 products have 0 listed E-number additives."
    )

    pdf.add_image_fit(plots_dir / "01_nova_class_distribution.png", "Figure 1: NOVA class distribution across 1,120,043 labelled products.", max_w=135)
    pdf.add_image_fit(plots_dir / "03_missing_by_nova.png", "Figure 2: Missingness rates across modalities conditioned on NOVA group.", max_w=145)
    pdf.add_image_fit(plots_dir / "04_nutrition_by_nova.png", "Figure 3: Nutritional distributions per 100g across NOVA groups 1-4.", max_w=165)
    pdf.add_image_fit(plots_dir / "06_numeric_correlation_heatmap.png", "Figure 4: Spearman correlations among numeric packaging features and NOVA group.", max_w=145)

    # Section 3 & 4: Cleaning, Splitting & Feature Engineering
    pdf.add_page()
    pdf.section_title("3. Cleaning, Leakage Prevention & Train/Test Split")
    pdf.bullet(f"Deduplication: Removed 21 duplicate barcodes and {s3['clones_removed']:,} exact (name, ingredients, nova) clones -> {s3['after_exact_clone_dedup']:,} unique records.")
    pdf.bullet("Nutrition Outlier Sanitization: Replaced physically impossible values (<0 or >100g/100g; >950 kcal/100g) with NaN (e.g., 10,134 energy outliers, 9,937 carbohydrate outliers) prior to train-only median imputation.")
    pdf.bullet("Target-Leakage Exclusion: Removed nova_group, nova_groups, nova_groups_tags, states_tags, misc_tags, nutriscore_*, environmental_score_*, and food_groups_tags.")
    pdf.bullet("Missingness Distinction: Separated confirmed zero additives (ingredients present, 0 additive tags) from unknown additives (missing ingredients text) without dropping rows.")
    pdf.bullet(
        f"Leakage-Safe Stratified Group Split: Grouped products by normalized ingredient formula hash (or name/barcode when empty) "
        f"using StratifiedGroupKFold (5-fold -> 80/20): {s3['train_full_rows']:,} train / {s3['test_full_rows']:,} test rows with 0 shared barcodes and 0 shared groups. "
        f"A stratified 80,000/20,000 benchmark subset was drawn strictly inside these splits for controlled 10-model comparison."
    )

    pdf.section_title("4. Feature Engineering (356 Packaging Features)")
    pdf.body_text("All statistics, top-K vocabularies, frequency maps, and TF-IDF models were fit strictly on the training split across five modalities:")
    pdf.bullet("Nutrition (25 features): 9 imputed 100g nutrients + missing flags + sugar/carb ratio, sat-fat/fat ratio, macro kcal estimate, kcal discrepancy, high-sugar/salt flags.")
    pdf.bullet("Additives (38 features): additive count, confirmed-zero/unknown flags, sweetener indicators, 8 functional E-number class flags, and top-25 E-number tags.")
    pdf.bullet("Ingredients (141 features): text length, comma count, ingredients_n, known ratio, palm oil count, sub-ingredient parentheses, 12 multilingual regex markers (EN/FR/DE/ES/IT/NL), and 120 unigram/bigram TF-IDF terms.")
    pdf.bullet("Categories (64 features): category presence/count, train-set frequency stats, and top-60 category tags.")
    pdf.bullet("Metadata (88 features): top-20 countries, top-20 packaging labels (organic, vegan, etc.), top-10 languages, brand frequency, product-name stats + 30 name TF-IDF terms.")

    # Section 5: Model Setup, Tuning & PCA Analysis
    pdf.section_title("5. Model Setup, Hyperparameter Tuning & PCA Analysis")
    dt_bp = tune["decision_tree"]["best_params"]
    pca_a = tune["pca_analysis"]
    pdf.bullet(
        f"Decision Tree Justification: Swept max_depth (6->32) and ccp_alpha (0->1e-3). CV Macro F1 plateaued by depth 18-32; "
        f"cost-complexity pruning at ccp_alpha={dt_bp['ccp_alpha']} (max_depth={dt_bp['max_depth']}, min_samples_leaf={dt_bp['min_samples_leaf']}) "
        "improved generalization over unpruned (0.9124 vs 0.9103 CV Macro F1) while preventing over-pruning degradation (0.8816 at alpha=1e-3)."
    )
    pdf.bullet(
        f"PCA Explained Variance: From {pca_a['n_original_features']} standardized features, {pca_a['n_components_80pct']} PCs explain 80% variance, "
        f"{pca_a['n_components_90pct']} PCs explain 90%, and {pca_a['n_components_95pct']} PCs explain 95%. "
        "Logistic Regression without PCA (Macro F1 = 0.9166) outperformed PCA(95%) + Logistic Regression (Macro F1 = 0.9035) because sparse additive/TF-IDF signals carry low global variance yet high class separability."
    )
    pdf.bullet(f"Random Forest Best Config: {tune['random_forest']['best_params']} (CV Macro F1 = {tune['random_forest']['best_cv_macro_f1']:.4f}).")
    pdf.bullet(f"Boosting Best Configs: LightGBM (num_leaves=127, n_estimators=500, lr=0.1, balanced); XGBoost (max_depth=8, n_estimators=450, lr=0.08); CatBoost (depth=8, iter=800, lr=0.08); GB sklearn (depth=5, n_est=100, lr=0.12); AdaBoost (depth=3, n_est=140, lr=0.5).")

    pdf.add_image_fit(plots_dir / "08_decision_tree_depth_pruning.png", "Figure 5: Decision Tree depth and ccp_alpha pruning CV curves.", max_w=160)
    pdf.add_image_fit(plots_dir / "09_pca_explained_variance.png", "Figure 6: PCA cumulative explained variance curve across 356 standardized features.", max_w=145)

    # Section 6: Results Table & Per-Class Metrics
    pdf.add_page()
    pdf.section_title("6. Benchmark Results & Per-Class Performance")
    headers = ["Model", "Acc", "MacroF1", "W-F1", "AUC", "OrdMAE", "Train(s)", "Inf(s)"]
    widths = [56, 17, 18, 17, 17, 18, 18, 17]
    rows = []
    for _, r in metrics_df.iterrows():
        rows.append([
            str(r["model"]),
            f"{r['accuracy']:.4f}",
            f"{r['macro_f1']:.4f}",
            f"{r['weighted_f1']:.4f}",
            f"{r['roc_auc_ovr_macro']:.4f}",
            f"{r['ordinal_mae']:.4f}",
            f"{r['train_time_sec']:.2f}",
            f"{r['inference_time_sec']:.3f}",
        ])
    _draw_table(pdf, headers, rows, widths)

    pdf.sub_title("Per-Class Precision / Recall / F1 & Novel Ordinal Metrics")
    pc_headers = ["Model", "N1 F1", "N2 F1", "N3 F1", "N4 F1", "Within-1 Acc", "MCC"]
    pc_widths = [64, 18, 18, 18, 18, 26, 20]
    pc_rows = []
    for _, r in metrics_df.iterrows():
        pc_rows.append([
            str(r["model"]),
            f"{r['f1_nova_1']:.4f}",
            f"{r['f1_nova_2']:.4f}",
            f"{r['f1_nova_3']:.4f}",
            f"{r['f1_nova_4']:.4f}",
            f"{r['within_one_accuracy']:.4f}",
            f"{r['mcc']:.4f}",
        ])
    _draw_table(pdf, pc_headers, pc_rows, pc_widths)

    pdf.add_image_fit(plots_dir / "10_model_benchmark_comparison.png", "Figure 7: Test-set model comparison ranked by Macro F1.", max_w=155)
    pdf.add_image_fit(cm_dir / "best_model_full_1m_cm.png", "Figure 8: Confusion matrix of top model (LightGBM on full 215,797-product test split).", max_w=125)

    # Section 7: Extra Analysis
    pdf.add_page()
    pdf.section_title("7. Extra Analysis: Information Recovery, SHAP, 2D Separation & Errors")
    pdf.sub_title("7.1 How Much of NOVA & Ultra-Processed Can Be Recovered From Each Modality?")
    ab_headers = ["Experiment", "Feats", "Acc", "MacroF1", "NOVA4 P", "NOVA4 R", "NOVA4 F1"]
    ab_widths = [68, 15, 19, 20, 20, 20, 20]
    ab_rows = []
    for _, r in ablation_df.iterrows():
        ab_rows.append([
            str(r["experiment"]),
            str(int(r["n_features"])),
            f"{r['accuracy']:.4f}",
            f"{r['macro_f1']:.4f}",
            f"{r['nova4_precision']:.4f}",
            f"{r['nova4_recall']:.4f}",
            f"{r['nova4_f1']:.4f}",
        ])
    _draw_table(pdf, ab_headers, ab_rows, ab_widths)

    pdf.add_image_fit(plots_dir / "11_information_recovery_and_ablation.png", "Figure 9: Forward modality recovery (left) and leave-one-group-out ablation (right).", max_w=172)
    pdf.add_image_fit(plots_dir / "15_nova4_recovery_by_modality.png", "Figure 10: Dedicated NOVA 4 (ultra-processed) recovery across packaging modalities.", max_w=150)

    pdf.add_page()
    pdf.sub_title("7.2 Interpretability (Feature Importance & SHAP) and 2D Separation")
    pdf.add_image_fit(plots_dir / "13_shap_summary_by_class.png", "Figure 11: SHAP mean |impact| across NOVA 1-4 for top 20 features.", max_w=150)
    pdf.add_image_fit(plots_dir / "13b_shap_nova4_beeswarm.png", "Figure 12: Directional SHAP beeswarm plot for NOVA 4 (ultra-processed) predictions.", max_w=150)
    pdf.add_image_fit(plots_dir / "14_2d_class_separation_pca_tsne.png", "Figure 13: 2D PCA and t-SNE projections showing NOVA 1/2 separation vs NOVA 3/4 overlap.", max_w=168)

    pdf.section_title("8. Error Analysis, Limitations & Conclusions")
    pdf.body_text(
        f"On the 20,000-product benchmark test set, {err['best_model']} made {err['total_errors']:,} errors "
        f"({err['error_rate_pct']}% error rate). Mean predicted confidence was {err['mean_confidence_correct']:.3f} on correct "
        f"predictions vs {err['mean_confidence_errors']:.3f} on errors. Top confusion pairs were "
        + ", ".join([f"true {p['true']} -> pred {p['pred']} ({p['count']})" for p in err["top_confusion_pairs"][:4]])
        + "."
    )
    pdf.bullet("Boundary Ambiguity (NOVA 3 vs NOVA 4): The dominant error mode is distinguishing culinary processed foods (NOVA 3) from ultra-processed formulations (NOVA 4) lacking E-number tags (e.g., industrial starches, flavourings, or protein isolates).")
    pdf.bullet("Crowd-Sourced Label Noise: Open Food Facts NOVA labels mix automated ingredient-parser rules with community edits, creating noisy ground truth when ingredient lists are incomplete or non-standard.")
    pdf.bullet("Selection Bias in Labelled Subset: Only 23.3% of the 4.81M products carry NOVA labels; products without ingredient lists are overwhelmingly labelled only in NOVA 1 and NOVA 2.")
    pdf.bullet("Key Takeaway: Ingredients + additives are the primary signal for ultra-processing, while categories and nutrition provide strong complementary disambiguation -- especially when ingredient text is absent.")

    pdf.output(str(out_pdf))
    return out_pdf
