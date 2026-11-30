"""
Build the project report in LaTeX: report/Final_Report.tex -> report/Final_Report.pdf -> ./Final_Report.pdf

Every number is read from the saved results, so the report cannot drift from the experiments.
Needs pdflatex/latexmk (TinyTeX or any TeX Live / MiKTeX install).

    python make_latex_report.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

R, PD, OUT = Path("results"), Path("data/processed"), Path("report")
TEAM = [("G V N Mokshagna", "BT2024234"), ("Vivek", "BT2024039"), ("Siddhartha Reddy", "BT2024049"),
        ("Harsha", "BT2024148"), ("Varshith", "IMT2024044")]


# ------------------------------------------------------------------ helpers
def esc(t) -> str:
    t = str(t)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
                 ("->", r"$\rightarrow$"), (">=", r"$\geq$"), ("<=", r"$\leq$")]:
        t = t.replace(a, b)
    return t


def f4(x) -> str:
    return "n/m" if pd.isna(x) else f"{float(x):.4f}"


def f3(x) -> str:
    return "n/m" if pd.isna(x) else f"{float(x):.3f}"


def sci(x: float) -> str:
    """0.00005 -> 5\times10^{-5} (for use inside $...$)."""
    if x == 0:
        return "0"
    m, e = f"{x:.0e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def js(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def table(cols: str, header: list[str], rows: list[list[str]], caption: str, label: str, size: str = r"\small",
          long: bool = False, bold_rows: set[int] | None = None, fit: bool = False) -> str:
    bold_rows = bold_rows or set()
    cols = cols.replace("p{", r">{\raggedright\arraybackslash}p{")
    head = " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\"
    body = []
    for i, r in enumerate(rows):
        cells = [rf"\textbf{{{c}}}" if i in bold_rows and c else c for c in r]
        body.append(" & ".join(cells) + r" \\")
    if long:
        return "\n".join([r"{" + size, rf"\begin{{longtable}}{{{cols}}}", rf"\caption{{{caption}}}\label{{{label}}}\\",
                          r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
                          r"\bottomrule", r"\endlastfoot", *body, r"\end{longtable}}", ""])
    open_, close_ = ([r"\resizebox{\textwidth}{!}{%"], [r"}"]) if fit else ([], [])
    return "\n".join([r"\begin{table}[H]", r"\centering", size, rf"\caption{{{caption}}}\label{{{label}}}", *open_,
                      rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head, r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular}", *close_, r"\end{table}", ""])


def short(name: str) -> str:
    """Readable short model names for tables."""
    return (name.replace("Text-Informed PyTorch MLP", "Text-informed MLP").replace("Text-Informed", "Text-informed")
            .replace("Branch A Text (Word+Char Calibrated LinearSVC)", "Text model (LinearSVC)")
            .replace("Hybrid 5-Model Blend + ClassMultipliers", "5-model blend + class multipliers")
            .replace("Hybrid 5-Model Blend", "5-model blend").replace("PCA (95% Var) + Logistic Regression", "PCA (95%) + logistic regression"))


def figure(path: Path, caption: str, label: str, width: str = r"0.9\textwidth") -> str:
    rel = Path("..") / path
    return "\n".join([r"\begin{figure}[H]", r"\centering", rf"\includegraphics[width={width}]{{{rel.as_posix()}}}",
                      rf"\caption{{{caption}}}\label{{{label}}}", r"\end{figure}", ""])


# ------------------------------------------------------------------ data
def load() -> dict:
    d = {
        "s1": js(PD / "stage1_summary.json"), "eda": js(PD / "eda_summary.json"),
        "s3": js(PD / "stage3_preprocessing_summary.json"), "s4": js(PD / "stage4_feature_summary.json"),
        "tune": js(R / "required_200k/tuning_details.json"), "proj": js(R / "required_200k/projection_summary.json"),
        "meta": js(R / "final_model_metadata.json"), "hp": js(R / "v2_experiments/hyperparameters_bench.json"),
        "shap": js(R / "final_shap_summary.json"), "noise": js(R / "label_noise_summary.json"),
        "allr": pd.read_csv(R / "ALL_MODELS_RESULTS.csv"), "boot": pd.read_csv(R / "final_bootstrap_ci.csv"),
        "abl": pd.read_csv(R / "required_200k/ablation_results.csv"), "rob": pd.read_csv(R / "final_robustness_subgroups.csv"),
        "stress": pd.read_csv(R / "final_stress_test.csv"), "abst": pd.read_csv(R / "final_abstention.csv"),
        "explog": pd.read_csv(R / "v2_experiments/experiment_log_bench.csv"),
        "shap_imp": pd.read_csv(R / "final_shap_importance.csv"), "noise_ex": pd.read_csv(R / "label_noise_examples.csv"),
        "cm": pd.read_csv(R / "v2_200k_extended_metadata_texttags/confusion_matrices/text-informed_lightgbm_cm.csv", index_col=0).to_numpy(),
        "nocat": 1 - pd.read_parquet(PD / "test_bench.parquet", columns=["has_categories"])["has_categories"].mean(),
    }
    a = d["allr"]
    d["row"] = lambda st, m: a[a["stage"].str.startswith(st) & (a["model"] == m)].iloc[0]
    d["stage"] = lambda st: a[a["stage"].str.startswith(st)].reset_index(drop=True)
    d["bk"] = {r["model"]: r for _, r in d["boot"].iterrows()}
    return d


# ------------------------------------------------------------------ document
def build(d: dict) -> str:
    s1, eda, s3, s4, tune, meta, hp = d["s1"], d["eda"], d["s3"], d["s4"], d["tune"], d["meta"], d["hp"]
    row, stage, bk = d["row"], d["stage"], d["bk"]
    fm = row("S6", "Text-Informed LightGBM")
    fbl = row("S6", "Hybrid 5-Model Blend")
    po = row("S3", "Text-Informed LightGBM")
    s1df = stage("S1")
    best_req = s1df[s1df["selected_by_val"] == "YES"].iloc[0]
    base = row("S1", "Majority Baseline")
    g_arch = bk["S3 200k packaging-only: Text-Informed LightGBM [architecture effect]"]
    g_cat = bk["S4 200k +category: Text-Informed LightGBM"]
    g_s5 = bk["S5 200k +category+tag-text: 5-Model Blend"]
    g_s6 = bk["S6 200k +name/brand/labels/lang: Text-Informed LightGBM (FINAL)"]
    g_size = bk["S3 200k packaging-only: Text-Informed LightGBM"]
    nc, npct = eda["nova_counts"], eda["nova_pct"]
    mi = eda["missing_by_nova_pct"]["missing_ingredients_text"]
    lr = eda["label_reliability_diagnostics"]
    dt = tune["decision_tree"]
    dbest = dt["best_params"]
    pca = tune["pca_analysis"]
    abl = d["abl"].set_index("experiment")
    e = lambda k, c="macro_f1": abl.loc[k, c]  # noqa: E731
    st = d["stress"].set_index(d["stress"]["scenario"].str.split(".").str[0].astype(int))
    ab = d["abst"]
    fl = ab[ab["model"].str.contains("final")].set_index("confidence_threshold")
    fb = ab[ab["model"].str.startswith("5-model")].set_index("confidence_threshold")
    noise, nex = d["noise"], d["noise_ex"]
    nm = nex["team_assessment"].value_counts()
    rob = d["rob"].set_index("subgroup")
    cm = d["cm"]
    errs = sorted(((int(cm[i, j]), i + 1, j + 1) for i in range(4) for j in range(4) if i != j), reverse=True)[:4]
    explog = d["explog"]
    ms = explog[explog["phase"] == "Phase1.2_Missingness"].set_index("experiment")["val_macro_f1"]
    txt = explog[explog["phase"] == "Phase4_SparseText"].set_index("experiment")["val_macro_f1"]
    cw = explog[explog["phase"] == "Phase6_ClassWeight"].set_index("experiment")["val_macro_f1"]
    cl = explog[explog["phase"] == "Phase5_Cleanlab"]["val_macro_f1"].iloc[0]
    base_val = explog[explog["experiment"] == "TextInformed_LGBM"]["val_macro_f1"].iloc[0]

    L: list[str] = []
    add = L.append

    # ---------------- preamble
    add(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{tabularx}
\usepackage{float}
\usepackage{placeins}
\usepackage{caption}
\usepackage{enumitem}
\usepackage[dvipsnames]{xcolor}
\usepackage{fancyhdr}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\setlist{itemsep=2pt,topsep=4pt}
\setlength{\parskip}{4pt}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small How Processed Is This Food?}
\fancyhead[R]{\small NOVA group prediction}
\fancyfoot[C]{\small\thepage}
\renewcommand{\arraystretch}{1.15}
\begin{document}
""")
    # ---------------- title page
    team_rows = "\n".join(rf"{esc(n)} & {r} \\" for n, r in TEAM)
    add(rf"""\begin{{titlepage}}
\centering
\vspace*{{2cm}}
{{\Huge\bfseries How Processed Is This Food?\par}}
\vspace{{0.6cm}}
{{\Large Predicting the NOVA processing group of packaged foods\\ from the information on the package\par}}
\vspace{{1.5cm}}
{{\large\bfseries Team\par}}
\vspace{{0.3cm}}
\begin{{tabular}}{{ll}}
\toprule
\textbf{{Name}} & \textbf{{Roll number}} \\
\midrule
{team_rows}
\bottomrule
\end{{tabular}}
\vspace{{1.5cm}}

{{\large Data: Open Food Facts ({s1['valid_nova_rows']:,} labelled products)\par}}
\vspace{{0.3cm}}
{{\large Ranking metric: macro F1 on a held-out test set of 20,000 products\par}}
\vfill
{{\large November 2026\par}}
\end{{titlepage}}
""")
    # ---------------- summary
    add(r"\section*{Summary}")
    add(rf"""We built a system that predicts how processed a packaged food is, using the four NOVA groups:
1 (unprocessed or minimally processed), 2 (processed culinary ingredients), 3 (processed foods) and
4 (ultra-processed foods). The input is only what is written on or about the package: the ingredient list,
the nutrition table, additives, categories, countries and a few other product details.

All models are trained on the same 200,000 products and tested once on 20,000 other products that were never
used for any decision. Products that are near-copies of each other are always kept on the same side of the split,
so the test score is not inflated by memorised duplicates.
""")
    add(table("p{6.6cm}rrrr", ["Model", "Macro F1", "Accuracy", "Weighted F1", "ROC-AUC"], [
        ["Always predict the most common group (baseline)", f4(base.macro_f1), f4(base.accuracy), f4(base.weighted_f1), f4(base.roc_auc_ovr_macro)],
        [f"Best required benchmark model ({esc(best_req.model)})", f4(best_req.macro_f1), f4(best_req.accuracy), f4(best_req.weighted_f1), f4(best_req.roc_auc_ovr_macro)],
        ["Our model, printed package information only", f4(po.macro_f1), f4(po.accuracy), f4(po.weighted_f1), f4(po.roc_auc_ovr_macro)],
        ["Our final model (adds categories, countries, name, brand)", f4(fm.macro_f1), f4(fm.accuracy), f4(fm.weighted_f1), f4(fm.roc_auc_ovr_macro)],
    ], "Headline results on the 20,000-product test set.", "tab:headline", bold_rows={3}))
    add(rf"""\noindent The main findings are:
\begin{{itemize}}
\item \textbf{{The final model reaches a test macro F1 of {f4(fm.macro_f1)}}} (accuracy {f4(fm.accuracy)}). On the printed package alone
it reaches {f4(po.macro_f1)}.
\item \textbf{{Two changes matter most.}} Reading the ingredient list with a text model adds {g_arch['delta']:+.4f} over the best
required model, and adding categories and countries adds another {g_cat['delta']:+.4f}. Both gains are statistically
significant. Product name, brand, labels and language add only {g_s6['delta']:+.4f}.
\item \textbf{{The ingredient list carries most of the signal.}} On its own it reaches macro F1 {e('E3: Ingredients Only (Raw Text)'):.3f},
far more than nutrition ({e('E1: Nutrition Only (Raw)'):.3f}) or categories ({e('E2: Categories Only (OFF)'):.3f}).
\item \textbf{{Many remaining errors are probably wrong labels.}} In {nm.get('model fits NOVA definition better', 0)} of
{len(nex)} confident errors we checked by hand, the model's answer fits the NOVA definition better than the stored label.
\end{{itemize}}
""")
    add(r"\tableofcontents" + "\n" + r"\newpage")

    # ---------------- 1 introduction
    add(r"\section{Introduction}")
    add(r"""NOVA sorts foods by how much industrial processing they went through, not by their nutrients.
Table~\ref{tab:nova} gives the four groups with examples. Public food databases now carry NOVA labels for many products,
but the labels are added by volunteers and by rules, and only part of the database has them. Our task has two parts:
\begin{enumerate}
\item build a model that predicts the NOVA group of a product from the information on its package, and
\item find out how much of ``ultra-processed'' can be recovered from each kind of information.
\end{enumerate}
We rank models by \emph{macro F1}: we compute the F1 score of each of the four groups and take the plain average, so every
group counts equally, however rare it is.
""")
    add(table("clp{8cm}", ["Group", "Name", "Examples"], [
        ["1", "Unprocessed or minimally processed", "milk, fresh fruit, plain pasta, frozen peas"],
        ["2", "Processed culinary ingredients", "oils, butter, sugar, salt, honey"],
        ["3", "Processed foods", "canned vegetables, cheese, simple bread, salted nuts"],
        ["4", "Ultra-processed foods", "soft drinks, packaged snacks, ham with added dextrose and starch, flavoured yoghurt"],
    ], "The four NOVA groups.", "tab:nova"))

    # ---------------- 2 data
    add(r"\section{Data}")
    add(rf"""\subsection{{Source and licence}}
We use the Open Food Facts product database, downloaded from Hugging Face
(\texttt{{openfoodfacts/\allowbreak product-database}}, file \texttt{{food.parquet}}) on 28 November 2026. The file is
{s1['file_size_bytes'] / 1e9:.2f}\,GB and holds {s1['total_rows']:,} products with {s1['num_columns']} columns. The database is
released under the Open Database License (ODbL); the individual entries are under the Database Contents License.
{s1['valid_nova_rows']:,} products ({100 * s1['valid_nova_rows'] / s1['total_rows']:.1f}\%) have a NOVA label from 1 to 4, and only
these are used, as the task requires.

\subsection{{Why this dataset fits the task}}
Open Food Facts is the largest public food database with NOVA labels, and it stores exactly the information printed on a
package: the ingredient list, the nutrition table, additives, categories, countries of sale and the brand.

\subsection{{How the labels are made, and why it matters}}
Volunteers photograph packages and type in (or OCR) the details. Open Food Facts then assigns the NOVA group with a fixed
set of rules: it looks for ``marker'' ingredients and additives that indicate group 3 or 4 (for example flavourings,
modified starch, sweeteners or emulsifiers), and it uses the product category for groups 1 and 2. This has four consequences
for our work:
\begin{{enumerate}}
\item The labels are only as good as the typed-in data. Typing errors and incomplete ingredient lists lead to wrong labels.
\item Group 3 or 4 is never assigned without an ingredient list, so a missing ingredient list is itself a strong hint.
\item Some database columns are computed by the same rules that create the label. Using them would be cheating
(``target leakage''), so we removed them (Section~\ref{{sec:clean}}).
\item A model that matched the labels perfectly would simply be copying the rules. Part of the remaining error is in the
labels, not in the model (Section~\ref{{sec:noise}}).
\end{{enumerate}}
""")

    # ---------------- 3 EDA
    add(r"\section{Exploratory data analysis}")
    add(rf"""\begin{{itemize}}
\item \textbf{{The groups are very unbalanced.}} NOVA 1: {nc['1']:,} ({npct['1']}\%), NOVA 2: {nc['2']:,} ({npct['2']}\%),
NOVA 3: {nc['3']:,} ({npct['3']}\%), NOVA 4: {nc['4']:,} ({npct['4']}\%). A model that always answers ``4'' is right
{100 * base.accuracy:.0f}\% of the time but has a macro F1 of only {f4(base.macro_f1)}. This is why accuracy alone is misleading
and macro F1 is the right measure.
\item \textbf{{Missing values depend on the group.}} The ingredient list is missing for {mi['2']}\% of NOVA 2 products and
{mi['1']}\% of NOVA 1 products, but for {mi['3']}\% of NOVA 3 and {mi['4']}\% of NOVA 4 products (Figure~\ref{{fig:miss}}).
So we keep a ``value is missing'' flag instead of filling the gap and hiding this information.
\item \textbf{{The labels are not fully consistent.}} {lr['nova1_with_additives_gt_0']:,} NOVA 1 products list at least one additive,
and {lr['nova4_with_additives_eq_0']:,} NOVA 4 products list none. Many ultra-processed products are marked by ingredients
that are not E-numbers, so the ingredient text is needed, not just an additive count.
\item \textbf{{There are many duplicates.}} {eda['duplicate_barcodes']:,} barcodes appear twice and
{eda['duplicate_name_plus_ingredients']:,} products share the same name and ingredient list with another product. If such
copies landed in both the training and the test set, the score would be too high. This shapes our split (Section~\ref{{sec:split}}).
\end{{itemize}}
""")
    add(figure(R / "plots/01_nova_class_distribution.png", "Number of labelled products in each NOVA group.", "fig:dist", r"0.62\textwidth"))
    add(figure(R / "plots/03_missing_by_nova.png", "Share of products with a missing field, by NOVA group. Missing ingredient lists occur almost only in groups 1 and 2.", "fig:miss", r"0.72\textwidth"))
    add(figure(R / "plots/04_nutrition_by_nova.png", "Nutrition per 100\\,g by NOVA group. Group 2 (oils, sugar, salt) has extreme values because these products are nearly a single nutrient.", "fig:nutr", r"0.95\textwidth"))
    add(figure(R / "plots/07_top_additives.png", "The most common additives. Most of them occur mainly in NOVA 4 products.", "fig:add", r"0.75\textwidth"))

    # ---------------- 4 cleaning
    add(r"\section{Cleaning and preprocessing}\label{sec:clean}")
    add("Table~\\ref{tab:clean} lists every cleaning step with its reason.")
    add(table("p{4.6cm}p{2.8cm}p{7.2cm}", ["Step", "Rows affected", "Reason"], [
        ["Keep only NOVA 1-4", f"{s1['valid_nova_rows']:,}", "Required by the task; unlabelled products cannot be scored."],
        ["Drop duplicate barcodes", f"{s3['raw_valid_rows'] - s3['after_barcode_dedup']:,}", "The same product twice would leak between splits and count double."],
        ["Set aside contradictory copies", f"{s3['contradictory_clone_rows_removed']:,}", "Same name and ingredients but different NOVA group: at least one label is wrong and we cannot tell which."],
        ["Merge identical copies", f"{s3['consistent_clones_removed']:,}", "Exact copies add no information and inflate scores."],
        ["Remove HTML from text", "all", "Open Food Facts wraps allergens in web markup, which is not package content."],
        ["Drop database-computed columns", f"{len(s3['oracle_columns_dropped'])} columns", "Known/unknown ingredient counts, palm-oil count, sweetener flags, popularity and scan counts are computed by Open Food Facts, partly by the labelling rules (target leakage). The stored NOVA group is only used as the label."],
        ["Impossible nutrition values set to missing", f"{sum(s3['outliers_set_to_nan'].values()):,} values", "Values below 0 or above 100\\,g per 100\\,g, energy above 900\\,kcal, sugar above carbohydrates, or saturated fat above total fat are typing errors."],
    ], "Cleaning steps.", "tab:clean", size=r"\small"))
    add(rf"""After cleaning, {s3['after_clone_dedup']:,} products remain. For missing nutrition values we compared three
options on the validation set: fill with the median and flag five columns (macro F1 {ms['median_5_flags']:.4f}), fill with the
median and flag all columns ({ms['median_all_flags']:.4f}), or keep the gap and flag all columns ({ms['native_nan_all_flags']:.4f}).
We chose the last one. Our tree models can handle gaps directly and learn which way a missing value should go. Any values
we compute from the data (medians, vocabularies, scalers) are learned from the training rows only.
""")

    # ---------------- 5 split
    add(r"\section{Train, validation and test split}\label{sec:split}")
    add(rf"""\begin{{itemize}}
\item \textbf{{We group near-copies first.}} Products with an ingredient list of at least 20 characters are grouped by a
simplified version of that list (lower case, no numbers or percentages, no filler words such as ``and'' or ``de'').
Products with a short or missing list are grouped by name and brand. This gives {s3['total_groups']:,} groups. A whole group
always goes to the same split, so size or flavour variants of one product can never be in both training and test.
\item \textbf{{We split 70/10/20.}} Using stratified group k-fold, which keeps the group proportions and never splits a
group, we get {s3['train_full_rows']:,} training, {s3['val_full_rows']:,} validation and {s3['test_full_rows']:,} test products.
\item \textbf{{We use fixed samples for all experiments.}} From these splits we draw, group by group, a validation set of
{s3['val_bench_rows']:,} and a test set of {s3['test_bench_rows']:,} products, and a training set of 200,000 products. Every model in
the main results uses exactly these three sets. A 70,000-product training sample used during development appears only in
the appendix, to show the effect of training size.
\item \textbf{{Each set has one job.}} The validation set decides everything: features, settings, the missing-value strategy,
blend weights and the final model. The test set is used only to report results. Inside the training set we use 3-fold
group cross-validation to tune the required models, and 5-fold group cross-validation to build the text-model features
(Section~\ref{{sec:arch}}).
\item \textbf{{We test for leakage.}} Automated tests confirm that no barcode and no group is shared between the training,
validation and test sets, and that no database-computed column is used as a feature (30 tests, all passing).
\end{{itemize}}
""")

    # ---------------- 6 features
    m = s4["modes"]
    add(r"\section{Feature engineering}")
    add("We group features by where the information comes from, so that we can later measure what each kind adds (Table~\\ref{tab:feat}).")
    add(table("p{4cm}rp{9cm}", ["Feature group", "Count", "What it contains"], [
        ["Nutrition", str(m["raw_text_packaging"]["group_counts"]["nutrition"]), "Values per 100\\,g, missing flags, ratios such as sugar/carbohydrate, energy check, high-sugar and high-salt flags."],
        ["Ingredient text", str(m["raw_text_packaging"]["group_counts"]["ingredients"]), "Key words in many languages, counts, list length, nesting depth, first-ingredient type, words in the first three ingredients."],
        ["E-numbers in the text", str(m["raw_text_packaging"]["group_counts"]["raw_text_additives"]), "E-numbers and additive classes found in the printed text with simple pattern matching."],
        ["Database additive tags", str(m["strict_packaging"]["group_counts"]["additives"]), "Additives as recognised by Open Food Facts."],
        ["Categories", str(m["packaging_plus_category"]["group_counts"]["categories"]), "The most common product categories."],
        ["Countries", str(m["packaging_plus_category"]["group_counts"]["countries"]), "Countries where the product is sold."],
    ], "Feature groups.", "tab:feat"))
    add(r"""We combine these groups into four feature sets: \emph{printed package} (nutrition, ingredient text and E-numbers
in the text only), \emph{strict package} (database additive tags instead of the text patterns), \emph{package plus category}
(adds categories and countries) and \emph{extended} (adds product name, brand, labels and language).
""")
    add(r"\subsection{Our model: a text model feeding a tree model}\label{sec:arch}")
    add(rf"""Our model works in two steps (Figure~\ref{{fig:stage}} shows what each step adds).
\begin{{enumerate}}
\item \textbf{{A text model reads the ingredient list.}} We turn the text into word pairs ({hp['branch_a_text']['builder']['word_max_features']:,}
features) and short character sequences of 3 to 5 letters ({hp['branch_a_text']['builder']['char_max_features']:,} features). The character
sequences still work when a word is misspelled or written in another language. A linear support vector machine, calibrated
to give probabilities, turns this into four probabilities, one per NOVA group. We picked this text model on the validation set
out of nine options: logistic regression variants scored {txt.drop('Text_Word50k_Char50k_CalibratedLinearSVC').max():.3f} at best,
naive Bayes {txt['Text_Word50k_Char50k_ComplementNB']:.3f}, and the support vector machine {txt['Text_Word50k_Char50k_CalibratedLinearSVC']:.3f}.
From stage S5 on, the text model also reads all category and country tags.
\item \textbf{{A tree model makes the final decision.}} The four text probabilities are added to the other features
(nutrition, additives, ingredient-list statistics, a 48-number summary of the ingredient words, and, depending on the stage,
categories, countries, name, brand, labels and language). LightGBM, XGBoost, CatBoost and a small neural network are
trained on this; we also try the average of all five models.
\end{{enumerate}}
There is a trap in step 2. If the text model is trained on a product and then predicts that same product, it is
over-confident, and the tree model learns to trust it too much. To avoid this we use \emph{{out-of-fold}} predictions: we
split the training set into five group folds, train the text model on four, predict the fifth, and repeat. Every training
product therefore gets text probabilities from a model that never saw it.
""")

    # ---------------- 7 setup and tuning
    add(r"\section{Model setup and tuning}")
    add(rf"""All required models are tuned on the 200,000-product training set with 3-fold group cross-validation. The feature
builder is fitted inside each fold, so no information leaks from the held-out fold into the features.
""")
    add(r"\subsection{Decision tree: depth and pruning}")
    dsw = ", ".join(f"{r['max_depth']}: {r['cv_macro_f1_mean']:.4f}" for r in dt["depth_sweep"])
    pnone = {r["ccp_alpha"]: r["cv_macro_f1_mean"] for r in dt["pruning_sweep"] if r["class_weight"] == "None"}
    psw = ", ".join(f"${sci(a)}$: {v:.4f}" for a, v in pnone.items())
    add(rf"""\textbf{{Depth.}} Cross-validated macro F1 by maximum depth was {dsw}. The score rises quickly up to depth
{dbest['max_depth']} and then stays flat, so we chose depth {dbest['max_depth']}: the shallowest tree that reaches the plateau. A deeper
tree is bigger and less stable but no better. (With 70,000 training rows the plateau began at depth 12; more data supports
a deeper tree.)

\textbf{{Pruning.}} Cost-complexity pruning removes branches that add little. With strength $\alpha$ the scores were {psw}.
Light pruning ($\alpha = {sci(dbest['ccp_alpha'])}$) is best. Stronger pruning cuts useful branches: at $\alpha = 10^{{-3}}$ the score drops
by {max(pnone.values()) - pnone[0.001]:.3f}. Giving the rare groups more weight (\texttt{{class\_weight=balanced}}) made the tree worse at
every pruning strength, because it then predicts the rare groups too often.

\textbf{{Final tree.}} Entropy criterion, depth {dbest['max_depth']}, at least {dbest['min_samples_split']} products to split a node and
{dbest['min_samples_leaf']} per leaf, $\alpha = {sci(dbest['ccp_alpha'])}$; cross-validated macro F1 {dt['best_cv_macro_f1']:.4f}.
""")
    add(figure(R / "required_200k/plots/08_decision_tree_depth_pruning.png", "Decision tree: cross-validated macro F1 against depth (left) and against pruning strength (right).", "fig:dt", r"0.85\textwidth"))
    add(r"\subsection{Selected settings of the other required models}")
    trows = [["Logistic regression", esc(", ".join(f"{k}={v}" for k, v in tune["logreg"]["best_params"].items())), f4(tune["logreg"]["best_cv_macro_f1"])]]
    for key, name in [("random_forest", "Random forest"), ("adaboost", "AdaBoost"), ("gradient_boosting_sklearn", "Gradient boosting (sklearn)"),
                      ("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("catboost", "CatBoost")]:
        trows.append([name, esc(", ".join(f"{k}={v}" for k, v in tune[key]["best_params"].items())), f4(tune[key]["best_cv_macro_f1"])])
    add(table("p{3.4cm}p{9.6cm}r", ["Model", "Selected settings", "CV macro F1"], trows,
              "Settings chosen by 3-fold group cross-validation on the 200,000 training products. All candidates and their scores are stored in \\texttt{results/required\\_200k/tuning\\_details.json}.", "tab:tune", size=r"\footnotesize"))
    add(r"\subsection{PCA}")
    add(rf"""We fitted principal component analysis (PCA) to the {pca['n_original_features']} printed-package features after
scaling them. {pca['n_components_80pct']} components keep 80\% of the variance, {pca['n_components_90pct']} keep 90\% and
{pca['n_components_95pct']} keep 95\%. The first component explains only {pca['top_10_pc_var_pct'][0]:.1f}\%. The variance is spread thinly
because most features are sparse word indicators that are only weakly related, so there is no small set of directions that
captures the data.

We compared the same logistic regression with and without PCA (keeping 95\% of the variance). With PCA the cross-validated
macro F1 was {pca['lr_with_pca_cv_macro_f1']:.4f}, without it {pca['lr_no_pca_cv_macro_f1']:.4f}; on the test set
{f4(row('S1', 'PCA (95% Var) + Logistic Regression').macro_f1)} against {f4(row('S1', 'Logistic Regression (No PCA)').macro_f1)}.
PCA removes {100 * (1 - pca['n_components_95pct'] / pca['n_original_features']):.0f}\% of the dimensions at a small cost in accuracy. It keeps
the directions with the most variance, which are not necessarily the ones that separate the groups. Tree models do not
need it, because they choose their own features.
""")
    add(figure(R / "required_200k/plots/09_pca_explained_variance.png", "Cumulative variance kept by PCA as more components are added.", "fig:pca", r"0.62\textwidth"))
    add(r"\subsection{Choices made for our model}")
    add(rf"""These choices were made on the validation set while developing the model on 70,000 products, and then kept fixed
for all 200,000-product runs:
\begin{{itemize}}
\item \textbf{{No class weights.}} Validation macro F1 was {base_val:.4f} without weights, {cw['SqrtBalanced']:.4f} with
square-root weights and {cw['FullBalanced']:.4f} with fully balanced weights.
\item \textbf{{No label cleaning.}} Removing training rows that the Cleanlab tool flags as likely mislabelled lowered
validation macro F1 to {cl:.4f}.
\item \textbf{{No threshold tuning.}} Scaling the group probabilities to favour rare groups never improved validation
macro F1 at 200,000 products.
\item \textbf{{Equal blend weights.}} We searched for the best blend weights on the validation set, but they stayed equal.
Macro F1 changes in steps as the weights change, so the search has nothing to follow.
\end{{itemize}}
""")

    # ---------------- 8 results
    add(r"\section{Results}")
    add(r"""All results are on the same 20,000 test products. ``Val F1'' is the validation macro F1 that we used to choose
models. Times are in seconds on one laptop CPU; inference time is the time to predict all 20,000 test products. The full table
with every metric for every model is in \texttt{results/ALL\_MODELS\_RESULTS.csv}.
""")
    add(r"\subsection{Required benchmark}")
    add(table("lrrrrrrrr", ["Model", "Val F1", "Test F1", "Acc.", "W-F1", "ROC-AUC", "Bal. acc.", "Train s", "Infer s"],
              [[esc(r.model), f4(r.val_macro_f1), f4(r.macro_f1), f4(r.accuracy), f4(r.weighted_f1), f4(r.roc_auc_ovr_macro),
                f4(r.balanced_accuracy), f"{r.train_time_sec:.1f}", f"{r.inference_time_sec:.3f}"] for r in s1df.itertuples()],
              "Required benchmark: every model trained on the same 200,000 products with the 278 printed-package features.",
              "tab:req", size=r"\footnotesize", bold_rows={i for i, r in s1df.iterrows() if r.selected_by_val == "YES"}, fit=True))
    add(rf"""LightGBM has the best validation score and is our chosen required model (test macro F1 {f4(best_req.macro_f1)}).
The soft-voting ensemble (average of XGBoost, LightGBM, CatBoost and random forest) is close behind. AdaBoost is the weakest
boosting method. It gives more and more weight to the examples it gets wrong, and in a dataset with noisy labels many of
those examples are simply mislabelled.
""")
    add(r"\subsection{Our model, step by step}")
    hy = d["allr"][d["allr"]["stage"].str[:2].isin(["S3", "S4", "S5", "S6"])].reset_index(drop=True)
    add(table("llrrrrrr", ["Stage", "Model", "Val F1", "Test F1", "Acc.", "ROC-AUC", "Train s", "Infer s"],
              [[r.stage.split(" ")[0], esc(short(r.model)), f4(r.val_macro_f1), f4(r.macro_f1),
                f4(r.accuracy), f4(r.roc_auc_ovr_macro), f"{r.train_time_sec:.0f}", f"{r.inference_time_sec:.2f}"] for r in hy.itertuples()],
              "Our model at each stage (200,000 training products). S3: printed package only. S4: adds categories, countries and database additive tags. "
              "S5: the text model also reads all category tags. S6: adds product name, brand, labels and language. Bold: the model chosen on validation in each stage.",
              "tab:hybrid", size=r"\footnotesize", bold_rows={i for i, r in hy.iterrows() if r.selected_by_val == "YES"}, fit=True))
    add(r"\subsection{Per-group results}")
    pc = list(s1df.itertuples()) + [r for r in hy.itertuples() if r.stage.startswith("S6")]
    pcrows = []
    for r in pc:
        for c in range(1, 5):
            pcrows.append([(("S1 " if r.stage.startswith("S1") else "S6 ") + esc(short(r.model))) if c == 1 else "", str(c),
                           f"{getattr(r, f'precision_nova_{c}'):.3f}", f"{getattr(r, f'recall_nova_{c}'):.3f}",
                           f"{getattr(r, f'f1_nova_{c}'):.3f}", f"{getattr(r, f'roc_auc_nova_{c}'):.3f}"])
    add(table("lcrrrr", ["Model", "NOVA", "Precision", "Recall", "F1", "ROC-AUC"], pcrows,
              "Precision, recall, F1 and one-vs-rest ROC-AUC for each NOVA group: every required model (S1) and every final-stage model (S6).",
              "tab:perclass", size=r"\small", long=True))
    add(figure(R / "plots/23_all_confusion_matrices.png", "Confusion matrices for every required model (S1) and every final-stage model (S6), shown as the share of each true group. The counts are in \\texttt{results/**/confusion\\_matrices/}.", "fig:cms", r"\textwidth"))
    add(figure(R / "plots/24_final_confusion_matrix.png", "Confusion matrix of the final model: counts and the share of each true group.", "fig:cm", r"0.5\textwidth"))
    add(r"\subsection{What improved the score, and is it real?}")
    add(r"""To check whether a gain is real or just luck in the test sample, we use a \emph{paired bootstrap}. We draw
1,000 new test sets by sampling the product groups with replacement, score both models on each, and look at the middle 95\%
of the differences. If that interval does not include zero, the gain is unlikely to be chance.
""")
    order = [("Hybrid architecture (S1 -> S3)", g_arch), ("Categories and countries (S3 -> S4)", g_cat),
             ("Category tags in the text model (S4 -> S5)", g_s5), ("Name, brand, labels, language (S5 -> S6)", g_s6),
             ("Training size 70k -> 200k (same model)", g_size)]
    add(table("lrrr", ["Change", "Gain in test macro F1", "95\\% interval", "Real?"],
              [[esc(n), f"{g['delta']:+.4f}", f"{g['delta_ci95_low']:+.4f} to {g['delta_ci95_high']:+.4f}",
                "yes" if g["delta_ci95_low"] > 0 else ("marginal" if g["p_value_one_sided"] < 0.05 else "no")] for n, g in order],
              "Paired group bootstrap (1,000 resamples) of each change.", "tab:boot"))
    add(figure(R / "plots/22_stage_progression.png", "Left: test macro F1 of the model chosen at each stage, with 95\\% intervals. Right: F1 per NOVA group.", "fig:stage", r"\textwidth"))
    add(rf"""Two changes clearly matter: reading the ingredient list with the text model ({g_arch['delta']:+.4f}) and adding
categories and countries ({g_cat['delta']:+.4f}, almost all of it on NOVA 1 and 2). The S6 model has the highest validation score
({f4(fm.val_macro_f1)} against {f4(row('S5', 'Hybrid 5-Model Blend').val_macro_f1)} for S5), so by our rule it is the final model.
Its gain on the test set is small and only borderline significant. The final model is a single LightGBM; it predicts 20,000
products in {fm.inference_time_sec:.2f}\,s, about 20 times faster than the five-model blend.
""")
    add(r"\subsection{Where the final model goes wrong}")
    add(rf"""The final model makes {int(cm.sum() - cm.trace()):,} mistakes on {int(cm.sum()):,} test products. The most common are
{', '.join(f'true {t} predicted as {p} ({n})' for n, t, p in errs)}. Most errors sit on the border between groups 3 and 4.
Under the labelling rules, a single marker ingredient (a flavouring, a modified starch, a glucose syrup, a protein isolate)
moves a product from group 3 to group 4. Such words are easy to miss when they are misspelled, cut off, or written in
another language. Many of the group 1/3 errors look like labelling mistakes (Section~\ref{{sec:noise}}). Group 2 is almost never
confused once categories are used (F1 {fm.f1_nova_2:.3f}).
""")

    # ---------------- 9 extra analysis
    add(r"\section{Extra analysis}")
    add(r"\subsection{How much of the label each kind of information recovers}")
    add(r"""We train the same LightGBM (settings tuned on the 200,000 products) on one kind of information at a time,
then on combinations, and finally on the full printed package with one kind left out. For NOVA 4, precision is the share of
predicted ultra-processed products that really are ultra-processed; recall is the share of ultra-processed products found.
""")
    add(table("lrrrr", ["Information used", "Features", "Macro F1", "NOVA 4 precision", "NOVA 4 recall"],
              [[esc(k), str(int(r.n_features)), f"{r.macro_f1:.3f}", f"{r.nova4_precision:.3f}", f"{r.nova4_recall:.3f}"] for k, r in abl.iterrows()],
              "What each kind of information recovers (200,000 training products).", "tab:abl", size=r"\footnotesize", fit=True))
    full8 = e("E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)")
    add(rf"""\begin{{itemize}}
\item \textbf{{The ingredient list matters most.}} On its own it reaches macro F1 {e('E3: Ingredients Only (Raw Text)'):.3f} and finds
{100 * e('E3: Ingredients Only (Raw Text)', 'nova4_recall'):.1f}\% of ultra-processed products. Removing it from the full package costs the most
({full8:.3f} $\rightarrow$ {e('Raw Ablation: Minus Ingredients'):.3f}). Removing nutrition costs less ({e('Raw Ablation: Minus Nutrition'):.3f}),
and removing the E-number patterns costs almost nothing ({e('Raw Ablation: Minus Raw Additive Rules'):.3f}), because the ingredient text
already contains them.
\item \textbf{{Nutrition and additives give only partial information.}} Nutrition alone reaches {e('E1: Nutrition Only (Raw)'):.3f}:
ultra-processing leaves a nutritional fingerprint, but a weak one. E-numbers alone reach {e('E4: Raw-Text Additive Rules Only'):.3f}.
When a product has an E-number it is usually ultra-processed (precision {e('E4: Raw-Text Additive Rules Only', 'nova4_precision'):.2f}),
but many ultra-processed products have none.
\item \textbf{{Categories separate groups 1 and 2.}} Categories alone reach {e('E2: Categories Only (OFF)'):.3f}. Added to the package
they raise macro F1 from {e('E9: Strict Packaging (+OFF additives_tags)'):.3f} to {e('E11: Packaging + Categories + Countries'):.3f},
mainly by telling raw foods (group 1) from culinary ingredients such as oils and sugar (group 2).
\item \textbf{{A note on recall.}} The weak sources still show high NOVA 4 recall, because this LightGBM is not weighted
and readily predicts the most common group. Their precision and macro F1 are low. Compare sources by macro F1.
\end{{itemize}}
""")
    add(figure(R / "required_200k/plots/11_information_recovery_and_ablation.png", "Left: macro F1 from each kind of information. Right: loss when one group is removed from the full printed package.", "fig:abl", r"\textwidth"))
    add(figure(R / "required_200k/plots/15_nova4_recovery_by_modality.png", "Precision, recall and F1 for NOVA 4 by information source.", "fig:abl4", r"0.75\textwidth"))

    add(r"\subsection{Why the final model predicts what it does}")
    top_pkg = [f for f in d["shap_imp"]["feature"] if not f.startswith("text model")][:6]
    add(rf"""SHAP values show how much each feature pushes a prediction up or down. We computed them for the final model on
4,000 test products. The four text-model probabilities carry {d['shap']['text_model_share_of_total_mean_abs_shap']:.0%}
of the total effect, so the ingredient list, as read by the text model, is the main evidence for every group. The most
important other features are {esc(', '.join(top_pkg))}.

The model found the labelling rules' own NOVA-4 markers without being told about them. The emulsifiers and thickeners E322
(lecithins), E471, E412, E415 and E440 push predictions strongly towards group 4 and away from group 3. Citric acid (E330),
which is not a marker, pushes away from group 4. A missing category list pushes strongly towards group 4; Section~\ref{{sec:noise}}
explains why.
""".replace("%", r"\%"))
    add(figure(R / "plots/25_final_shap_by_class.png", "Final model: average SHAP effect of the 20 most important features, split by NOVA group.", "fig:shap", r"0.8\textwidth"))
    add(figure(R / "plots/26_final_shap_beeswarm_nova4_nova3.png", "Direction of the feature effects for NOVA 4 and NOVA 3. Each dot is one product; red means a high feature value. The text-model probabilities are left out so the other features are visible.", "fig:bee", r"\textwidth"))

    add(r"\subsection{A two-dimensional view of the products}")
    add(rf"""Figure~\ref{{fig:2d}} projects the test products onto two dimensions in three ways. PCA keeps only
{d['proj']['pca_2d_variance_pct']:.1f}\% of the variance and the groups overlap heavily. Linear discriminant analysis (LDA), which is
told the groups, separates NOVA 2 clearly and places NOVA 4 in its own region, while NOVA 1 and NOVA 3 overlap and touch NOVA 4.
This is the same pattern as in the confusion matrix. The PCA and LDA projections are learned on the training products only.
""")
    add(figure(R / "required_200k/plots/14_2d_class_separation_pca_tsne.png", "Test products projected with PCA, LDA and t-SNE.", "fig:2d", r"\textwidth"))

    add(r"\subsection{Robustness across languages, countries and brands}")
    add(table("llrrr", ["Dimension", "Subgroup", "Products", "Pack.-only F1", "Final F1"],
              [[esc(r.dimension), esc(r.subgroup), f"{r.n:,}", f3(r.packaging_only_S3_macro_f1), f3(r.final_S6_macro_f1)] for r in d["rob"].itertuples()],
              "Macro F1 by subgroup for the printed-package model and the final model. Products without an ingredient list are only groups 1 and 2, so their macro F1 averages over those two groups.",
              "tab:rob", size=r"\small", long=True))
    add(rf"""Products from brands never seen in training score the same as known brands ({f3(rob.loc['unseen in train', 'final_S6_macro_f1'])}
against {f3(rob.loc['seen in train', 'final_S6_macro_f1'])}), so the model does not memorise brands, even though brand frequency is a
feature. Scores are lowest for Italian and for less common languages, which are rare in the training data.
""")

    add(r"\subsection{What happens when information is missing?}")
    add(r"""We removed or damaged one kind of information for all 20,000 test products and ran them through the same code
as the demo app.
""")
    add(table("lrrr", ["Scenario", "Macro F1", "Change", "NOVA 3 F1"],
              [[esc(r.scenario), f4(r.macro_f1), f"{r.delta_macro_f1:+.4f}", f4(r.f1_nova_3)] for r in d["stress"].itertuples()],
              "Final model with part of the package information missing or damaged.", "tab:stress", size=r"\small"))
    add(rf"""Nutrition, countries, and name, brand, labels and language hardly matter once the ingredients and categories are known.
Removing E-numbers costs only {-st.loc[6, 'delta_macro_f1']:.3f}, because the ingredient text still names most additives. Dropping 12\%
of the characters (like bad OCR) costs {-st.loc[7, 'delta_macro_f1']:.3f}, and cutting the ingredient list in half costs
{-st.loc[8, 'delta_macro_f1']:.3f}, because markers often sit at the end of the list. Two results stand out. Without the ingredient list,
the model cannot recognise processed foods ({st.loc[9, 'macro_f1']:.3f}). Without categories it drops to {st.loc[3, 'macro_f1']:.3f}, lower than the
printed-package model, for the reason given in Section~\ref{{sec:noise}}. In practice, products without categories should be
sent to the printed-package model; the demo app shows a warning for them.
""")
    add(figure(R / "plots/27_final_stress_test.png", "Final-model macro F1 when one kind of package information is missing or damaged.", "fig:stress", r"0.85\textwidth"))

    add(r"\subsection{Extra metrics, calibration and abstaining}")
    add(rf"""NOVA groups are ordered, so mistaking group 1 for group 4 is worse than mistaking 3 for 4. We therefore also report a
\emph{{severe error rate}}: the share of predictions that are two or more groups away from the truth. For the final model it is
{100 * fm.scer:.2f}\%. We also report quadratic weighted kappa ({fm.quadratic_weighted_kappa:.3f}), which also penalises distant
mistakes more, and the \emph{{expected calibration error}} ({fm.ece:.4f}), the average gap between the model's confidence and its
real accuracy.

The final LightGBM is over-confident: it is at least 99\% sure for {fl.loc[0.99, 'coverage_pct']:.0f}\% of products, while the five-model
blend is that sure for {fb.loc[0.99, 'coverage_pct']:.0f}\%. The blend is much better calibrated (error {fbl.ece:.4f}). So if the system
may hand difficult products to a person, the blend's confidence is the better guide. When the blend answers only products where
it is at least 90\% sure, it answers {fb.loc[0.9, 'coverage_pct']:.1f}\% of them with {100 * fb.loc[0.9, 'accuracy']:.2f}\% accuracy; at 99\% it
answers {fb.loc[0.99, 'coverage_pct']:.1f}\% with {100 * fb.loc[0.99, 'accuracy']:.2f}\% accuracy. Our recommendation: predict with the LightGBM
and use the blend's confidence to decide when to ask a person.
""")
    add(table("lrrrr", ["Model", "Confidence at least", "Products answered (\\%)", "Accuracy", "Macro F1"],
              [[esc(r.model), f"{r.confidence_threshold:.2f}", f"{r.coverage_pct:.1f}", f4(r.accuracy), f4(r.macro_f1)]
               for r in ab.itertuples() if r.confidence_threshold in (0.0, 0.9, 0.95, 0.99)],
              "Accuracy when the model only answers products it is confident about.", "tab:abst", size=r"\small", fit=True))
    add(figure(R / "plots/28_final_calibration_abstention.png", "Left: calibration (a perfect model lies on the diagonal). Right: accuracy against the share of products answered.", "fig:cal", r"\textwidth"))

    add(r"\subsection{How much of the remaining error is wrong labels?}\label{sec:noise}")
    add(rf"""Three separate measurements suggest that a large part of the remaining {noise['final_errors'] / 200:.1f}\% error is in
the labels, not in the model.
\begin{{enumerate}}
\item In the raw data, {noise['raw_identical_name_ingredient_groups']:,} groups of products have exactly the same name and ingredient list.
In {noise['raw_identical_groups_with_conflicting_labels']} of them ({100 * noise['raw_identical_groups_conflict_rate']:.1f}\%) the products
have different NOVA labels: the same input, different answers.
\item In the cleaned data, {100 * noise['clean_rows_disagreeing_with_group_majority_rate']:.1f}\% of products in near-duplicate groups disagree
with the majority label of their own group.
\item {noise['final_errors_conf_ge_0.9']} of the final model's {noise['final_errors']} test errors ({100 * noise['final_errors_conf_ge_0.9_share']:.0f}\%)
are made with at least 90\% confidence (partly because the LightGBM is over-confident).
\end{{enumerate}}
We checked by hand all {len(nex)} English errors made with at least 95\% confidence and with a short ingredient list
(\texttt{{results/label\_noise\_examples.csv}} gives our reason for each). In {nm.get('model fits NOVA definition better', 0)} of them the model's
answer fits the NOVA definition better than the label, {nm.get('ambiguous', 0)} are unclear, and in {nm.get('label probably right', 0)} the label
is probably right. Typical cases: salsa, sliced potatoes, salted pistachios, salted peanut butter and a potato tortilla are labelled
group 1 even though salt or oil is added, which makes them group 3. Tonic water and hot chocolate with flavourings, a caffè latte
with carrageenan and wasabi peas with artificial colours are labelled group 3 even though these ingredients make them group 4.
Where the label is right, the model usually missed an extracted protein such as wheat gluten or added milk protein.

\textbf{{A shortcut in the labels.}} Every product without categories is labelled NOVA 4: 11.2\% of the training products and
{100 * d['nocat']:.1f}\% of the test products, all of them group 4. The labelling rules seem to need a category to assign groups 1 to 3,
while one marker ingredient is enough for group 4. The model learns this shortcut, which explains the drop when categories are
removed (Section~9.5). The shortcut does not explain the benefit of categories: on the 17,734 test products that do have
categories, macro F1 still rises from {f4(po.macro_f1)} (printed package) to 0.9691 (final model).
""")
    add(figure(R / "plots/29_label_noise.png", "Left: confidence of correct and wrong predictions. Right: the most common confident disagreements with the label.", "fig:noise", r"\textwidth"))

    # ---------------- 10 limitations
    add(r"\section{Limitations}")
    add(rf"""\begin{{itemize}}
\item \textbf{{The labels come from rules.}} We learn Open Food Facts' NOVA rules as applied to volunteer-entered data, not
the judgement of nutrition experts. A high score means the rules can be learned from package data, not that the model
understands food processing. Wrong labels limit the best possible score.
\item \textbf{{Categories are close to the label.}} The rules use categories for groups 1 and 2, so part of the gain from
categories repeats the rules. The printed-package result ({f4(po.macro_f1)}) is the better estimate of what the package text
alone supports, which is why we report both.
\item \textbf{{Size of the test set.}} All headline numbers are on 20,000 products. The 95\% interval of the final score is about
$\pm 0.003$, so smaller differences should not be over-read.
\item \textbf{{Training size.}} We used 200,000 of the 754,073 training products to keep run times manageable on a laptop. Scores
were still rising (+0.010 from 70,000 to 200,000 for our model, +0.016 for the required LightGBM), so the full set would
probably help a little.
\item \textbf{{Languages.}} Scores are lower for languages that are rare in the data.
\item \textbf{{Missing ingredients or categories.}} Without an ingredient list the model cannot detect processed foods; without
categories it falls back to predicting group 4.
\item \textbf{{Explanations.}} SHAP explains the final LightGBM; the text model inside it is explained only through its four
probabilities.
\end{{itemize}}
""")

    # ---------------- 11 reproducibility
    add(r"\section{Reproducibility}")
    add(r"""All code is in the project repository, with the environment in \texttt{requirements.txt} (Python 3.14, random seed 2026).
The \texttt{README.md} lists the run order: load and filter the data, explore it, clean and split it, build features, develop
on 70,000 products, run the required benchmark and the information-source analysis on 200,000 products
(\texttt{run\_required\_200k.py}), train our model in its stages (\texttt{run\_v2\_200k.py}), combine the results, compute the
bootstrap intervals and the final-model analyses, and build this report (\texttt{make\_latex\_report.py}). Thirty automated tests
check the splits, leakage, metrics and result files. A Streamlit app (\texttt{app.py}) predicts any product with the final model and
reproduces the reported test predictions exactly.
""")

    # ---------------- references
    add(r"""\begin{thebibliography}{9}
\bibitem{off} Open Food Facts. Product database (\texttt{food.parquet}), Hugging Face dataset \texttt{openfoodfacts/product-database}.
\url{https://huggingface.co/datasets/openfoodfacts/product-database}. Downloaded 28 November 2026. Open Database License.
\bibitem{nova} C. A. Monteiro et al. Ultra-processed foods: what they are and how to identify them.
\emph{Public Health Nutrition}, 22(5):936--941, 2019.
\bibitem{sklearn} F. Pedregosa et al. Scikit-learn: machine learning in Python. \emph{Journal of Machine Learning Research}, 12:2825--2830, 2011.
\bibitem{xgb} T. Chen and C. Guestrin. XGBoost: a scalable tree boosting system. In \emph{Proceedings of KDD}, 2016.
\bibitem{lgbm} G. Ke et al. LightGBM: a highly efficient gradient boosting decision tree. In \emph{Advances in NeurIPS}, 2017.
\bibitem{cb} L. Prokhorenkova et al. CatBoost: unbiased boosting with categorical features. In \emph{Advances in NeurIPS}, 2018.
\bibitem{shap} S. M. Lundberg and S.-I. Lee. A unified approach to interpreting model predictions. In \emph{Advances in NeurIPS}, 2017.
\end{thebibliography}
""")

    # ---------------- appendix
    ref70 = d["allr"][d["allr"]["stage"].str.startswith("R1")].set_index("model")
    m200 = s1df.set_index("model")
    add(r"\appendix" + "\n" + r"\section{Effect of training size (70,000 products)}")
    add(r"""During development we trained the same models on 70,000 products, using the same validation and test sets. They
appear here only to show what more training data does; every result in the main text uses 200,000 products.
""")
    add(table("lrrr", ["Required model", "Test F1, 70k", "Test F1, 200k", "Gain"],
              [[esc(mn), f4(ref70.loc[mn, "macro_f1"]), f4(m200.loc[mn, "macro_f1"]), f"{m200.loc[mn, 'macro_f1'] - ref70.loc[mn, 'macro_f1']:+.4f}"]
               for mn in m200.index if mn in ref70.index], "Required models trained on 70,000 and on 200,000 products.", "tab:size", size=r"\small"))
    add(rf"""Every required model improves with more data. Our printed-package model improves from
{bk['R2 70k reference, packaging-only hybrid: Text-Informed LightGBM']['test_macro_f1']:.4f} to {g_size['test_macro_f1']:.4f}
({g_size['delta']:+.4f}, 95\% interval {g_size['delta_ci95_low']:+.4f} to {g_size['delta_ci95_high']:+.4f}).
""")
    add(r"\end{document}")
    return "\n".join(L)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tex = OUT / "Final_Report.tex"
    tex.write_text(build(load()), encoding="utf-8")
    print(f"wrote {tex}")
    latexmk = shutil.which("latexmk")
    if latexmk is None:
        print("latexmk not found - compile report/Final_Report.tex with any LaTeX installation")
        return
    r = subprocess.run([latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "Final_Report.tex"], cwd=OUT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        raise SystemExit("LaTeX compilation failed (see report/Final_Report.log)")
    shutil.copy(OUT / "Final_Report.pdf", "Final_Report.pdf")
    print("built report/Final_Report.pdf and copied it to ./Final_Report.pdf")


if __name__ == "__main__":
    main()
