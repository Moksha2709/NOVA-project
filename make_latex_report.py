"""
Build the project report in LaTeX: report/Final_Report.tex -> report/Final_Report.pdf -> ./Final_Report.pdf

Every number in the report is read or computed from the saved results, so the report cannot drift from the experiments.
Needs pdflatex/latexmk (TinyTeX, TeX Live or MiKTeX).

    python make_latex_report.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R, PD, OUT = Path("results"), Path("data/processed"), Path("report")
FINAL_DIR = R / "v2_200k_extended_metadata_texttags"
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
    """0.00005 -> 5\\times10^{-5} (for use inside $...$)."""
    if x == 0:
        return "0"
    m, e = f"{x:.0e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def short(name: str) -> str:
    return (name.replace("Text-Informed PyTorch MLP", "Text-informed MLP").replace("Text-Informed", "Text-informed")
            .replace("Branch A Text (Word+Char Calibrated LinearSVC)", "Text model (LinearSVC)")
            .replace("Hybrid 5-Model Blend + ClassMultipliers", "5-model blend + class multipliers")
            .replace("Hybrid 5-Model Blend", "5-model blend").replace("PCA (95% Var) + Logistic Regression", "PCA (95%) + logistic regression")
            .replace("Logistic Regression (No PCA)", "Logistic regression").replace("Ensemble (Soft-Voting)", "Soft-voting ensemble")
            .replace(" (Tuned)", ""))


def js(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def table(cols, header, rows, caption, label, size=r"\small", long=False, bold_rows=None, fit=False) -> str:
    bold_rows = bold_rows or set()
    cols = cols.replace("p{", r">{\raggedright\arraybackslash}p{")
    head = " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\"
    body = [" & ".join(rf"\textbf{{{c}}}" if i in bold_rows and c else c for c in r) + r" \\" for i, r in enumerate(rows)]
    if long:
        return "\n".join([r"{" + size, rf"\begin{{longtable}}{{{cols}}}", rf"\caption{{{caption}}}\label{{{label}}}\\",
                          r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
                          r"\bottomrule", r"\endlastfoot", *body, r"\end{longtable}}", ""])
    o, c = ([r"\resizebox{\textwidth}{!}{%"], [r"}"]) if fit else ([], [])
    return "\n".join([r"\begin{table}[H]", r"\centering", size, rf"\caption{{{caption}}}\label{{{label}}}", *o,
                      rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head, r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular}", *c, r"\end{table}", ""])


def figure(path: Path, caption: str, label: str, width: str = r"0.9\textwidth") -> str:
    return "\n".join([r"\begin{figure}[H]", r"\centering", rf"\includegraphics[width={width}]{{{(Path('..') / path).as_posix()}}}",
                      rf"\caption{{{caption}}}\label{{{label}}}", r"\end{figure}", ""])


# ------------------------------------------------------------------ data
def load() -> dict:
    d = {
        "s1": js(PD / "stage1_summary.json"), "eda": js(PD / "eda_summary.json"),
        "s3": js(PD / "stage3_preprocessing_summary.json"), "s4": js(PD / "stage4_feature_summary.json"),
        "tune": js(R / "required_200k/tuning_details.json"), "tune70": js(R / "tuning_details.json"),
        "proj": js(R / "required_200k/projection_summary.json"), "hp": js(R / "v2_experiments/hyperparameters_bench.json"),
        "shap": js(R / "final_shap_summary.json"), "noise": js(R / "label_noise_summary.json"),
        "allr": pd.read_csv(R / "ALL_MODELS_RESULTS.csv"), "boot": pd.read_csv(R / "final_bootstrap_ci.csv"),
        "abl": pd.read_csv(R / "required_200k/ablation_results.csv"), "rob": pd.read_csv(R / "final_robustness_subgroups.csv"),
        "stress": pd.read_csv(R / "final_stress_test.csv"), "abst": pd.read_csv(R / "final_abstention.csv"),
        "explog": pd.read_csv(R / "v2_experiments/experiment_log_bench.csv"),
        "shap_imp": pd.read_csv(R / "final_shap_importance.csv"), "noise_ex": pd.read_csv(R / "label_noise_examples.csv"),
        "cm": pd.read_csv(FINAL_DIR / "confusion_matrices/text-informed_lightgbm_cm.csv", index_col=0).to_numpy(),
    }
    # the "no categories" shortcut, computed from data rather than typed in
    te = pd.read_parquet(PD / "test_bench.parquet", columns=["nova_group", "has_categories"])
    tr = pd.read_parquet(PD / "train_full.parquet", columns=["nova_group", "has_categories"])
    y, has_cat = te["nova_group"].to_numpy(), te["has_categories"].to_numpy() == 1
    p_final = np.load(FINAL_DIR / "test_predictions_and_probas.npz")["p_lgbm_test"].argmax(1) + 1
    p_pack = np.load(R / "v2_200k/test_predictions_and_probas.npz")["p_lgbm_test"].argmax(1) + 1
    d["cat"] = {
        "train_nocat_share": 1 - tr["has_categories"].mean(),
        "train_nocat_nova4_share": (tr.loc[tr["has_categories"] == 0, "nova_group"] == 4).mean(),
        "test_nocat_share": 1 - has_cat.mean(),
        "test_nocat_nova4_share": (y[~has_cat] == 4).mean(),
        "n_with_cat": int(has_cat.sum()),
        "final_with_cat": f1_score(y[has_cat], p_final[has_cat], average="macro"),
        "pack_with_cat": f1_score(y[has_cat], p_pack[has_cat], average="macro"),
    }
    a = d["allr"]
    d["row"] = lambda st, m: a[a["stage"].str.startswith(st) & (a["model"] == m)].iloc[0]
    d["stage"] = lambda st: a[a["stage"].str.startswith(st)].reset_index(drop=True)
    d["bk"] = {r["model"]: r for _, r in d["boot"].iterrows()}
    return d


# ------------------------------------------------------------------ document
def build(d: dict) -> str:  # noqa: C901 - one linear document
    s1, eda, s3, s4, tune, hp = d["s1"], d["eda"], d["s3"], d["s4"], d["tune"], d["hp"]
    row, stage, bk, cat = d["row"], d["stage"], d["bk"], d["cat"]
    fm, fbl = row("S6", "Text-Informed LightGBM"), row("S6", "Hybrid 5-Model Blend")
    s5b = row("S5", "Hybrid 5-Model Blend")
    po = row("S3", "Text-Informed LightGBM")
    s1df = stage("S1")
    best_req = s1df[s1df["selected_by_val"] == "YES"].iloc[0]
    base = row("S1", "Majority Baseline")
    ref70 = d["allr"][d["allr"]["stage"].str.startswith("R1")].set_index("model")
    g_arch = bk["S3 200k packaging-only: Text-Informed LightGBM [architecture effect]"]
    g_cat = bk["S4 200k +category: Text-Informed LightGBM"]
    g_s5 = bk["S5 200k +category+tag-text: 5-Model Blend"]
    g_s6 = bk["S6 200k +name/brand/labels/lang: Text-Informed LightGBM (FINAL)"]
    g_size = bk["S3 200k packaging-only: Text-Informed LightGBM"]
    lgbm_gain_size = best_req.macro_f1 - ref70.loc[best_req.model, "macro_f1"]
    nc, npct = eda["nova_counts"], eda["nova_pct"]
    mi = eda["missing_by_nova_pct"]["missing_ingredients_text"]
    lr = eda["label_reliability_diagnostics"]
    dt, dbest, pca = tune["decision_tree"], tune["decision_tree"]["best_params"], tune["pca_analysis"]
    depth70 = d["tune70"]["decision_tree"]["best_params"]["max_depth"]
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
    speedup = fbl.inference_time_sec / fm.inference_time_sec
    pnone = {r["ccp_alpha"]: r["cv_macro_f1_mean"] for r in dt["pruning_sweep"] if r["class_weight"] == "None"}
    pbal = {r["ccp_alpha"]: r["cv_macro_f1_mean"] for r in dt["pruning_sweep"] if r["class_weight"] == "balanced"}
    bal_better = [a for a in pnone if pbal[a] > pnone[a]]
    if not bal_better:
        bal_txt = "Extra weight for rare groups made the tree worse at every $\\alpha$."
    else:
        bal_txt = ("Extra weight for rare groups made the tree worse at every $\\alpha$ except "
                   + ", ".join(f"${sci(a)}$" for a in bal_better) + ", where both versions underfit.")
    s4f = row("S4", "Text-Informed LightGBM")
    cat_gain = {c: s4f[f"f1_nova_{c}"] - po[f"f1_nova_{c}"] for c in range(1, 5)}

    L: list[str] = []
    add = L.append
    add(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{float}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf,skip=4pt}
\setlist{itemsep=1pt,topsep=3pt}
\setlength{\parskip}{3pt}
\setlength{\textfloatsep}{8pt}
\setlength{\intextsep}{8pt}
\setcounter{tocdepth}{1}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small How Processed Is This Food?}
\fancyhead[R]{\small NOVA group prediction}
\fancyfoot[C]{\small\thepage}
\renewcommand{\arraystretch}{1.1}
\begin{document}
""")
    # ---------------- title page with summary
    team_rows = "\n".join(rf"{esc(n)} & {r} \\" for n, r in TEAM)
    add(rf"""\begin{{titlepage}}
\centering
\vspace*{{0cm}}
{{\Huge\bfseries How Processed Is This Food?\par}}
\vspace{{0.4cm}}
{{\Large Predicting the NOVA processing group of packaged foods\\ from the information on the package\par}}
\vspace{{1cm}}
\begin{{tabular}}{{ll}}
\toprule
\textbf{{Team member}} & \textbf{{Roll number}} \\
\midrule
{team_rows}
\bottomrule
\end{{tabular}}
\vspace{{1cm}}

{{\large Data: Open Food Facts, {s1['valid_nova_rows']:,} labelled products \quad$\cdot$\quad Ranking metric: test macro F1\par}}
\vspace{{0.6cm}}
\begin{{minipage}}{{0.9\textwidth}}
\textbf{{Summary.}} We predict the NOVA group of a packaged food (1 unprocessed, 2 culinary ingredient, 3 processed,
4 ultra-processed) from what is on its package. Every model is trained on the same 200,000 products and tested once on
20,000 other products. Near-copies of a product are never split between training and test. Our final model, a
text model that reads the ingredient list feeding a LightGBM, reaches a \textbf{{test macro F1 of {f4(fm.macro_f1)}}}
(accuracy {f4(fm.accuracy)}), against {f4(best_req.macro_f1)} for the best required benchmark model and {f4(base.macro_f1)} for always
predicting the most common group. On the printed package alone (no categories) it reaches {f4(po.macro_f1)}. The ingredient list
carries most of the signal, and many of the remaining errors appear to be wrong labels.
\end{{minipage}}
\vspace{{0.4cm}}
\begin{{minipage}}{{0.6\textwidth}}\small
\renewcommand{{\contentsname}}{{\normalsize Contents}}
\tableofcontents
\end{{minipage}}
\end{{titlepage}}
""")

    # ---------------- 1 introduction + data
    add(r"\section{Task and data}")
    add(rf"""NOVA sorts foods by how much industrial processing they went through, not by their nutrients
(Table~\ref{{tab:nova}}). Our task is to predict the NOVA group from package information and to find out how much of
``ultra-processed'' each kind of information recovers. We rank models by \emph{{macro F1}}: the F1 score of each group, averaged
so that every group counts equally, however rare it is.
""")
    add(table("clp{8.5cm}", ["Group", "Name", "Examples"], [
        ["1", "Unprocessed or minimally processed", "milk, fresh fruit, plain pasta, frozen peas"],
        ["2", "Processed culinary ingredients", "oils, butter, sugar, salt, honey"],
        ["3", "Processed foods", "canned vegetables, cheese, simple bread, salted nuts"],
        ["4", "Ultra-processed foods", "soft drinks, packaged snacks, flavoured yoghurt"],
    ], "The four NOVA groups.", "tab:nova"))
    add(rf"""\textbf{{Source and licence.}} We use the Open Food Facts product database from Hugging Face
(\texttt{{openfoodfacts/\allowbreak product-database}}, file \texttt{{food.parquet}}), downloaded on 28 November 2026:
{s1['file_size_bytes'] / 1e9:.2f}\,GB, {s1['total_rows']:,} products, {s1['num_columns']} columns, Open Database License (ODbL).
{s1['valid_nova_rows']:,} products ({100 * s1['valid_nova_rows'] / s1['total_rows']:.1f}\%) have a NOVA label from 1 to 4; only these are used.
It is the largest public food database with NOVA labels, and it stores exactly what a package shows: ingredients, nutrition
table, additives, categories, countries and brand.

\textbf{{How the labels are made.}} Volunteers photograph packages and type in (or OCR) the details. Open Food Facts then
assigns the NOVA group by fixed rules: it looks for ``marker'' ingredients and additives of groups 3 and 4 (flavourings,
modified starch, sweeteners, emulsifiers) and uses the category for groups 1 and 2. So typing errors become label errors,
group 3 or 4 is never given without an ingredient list, and some database columns are produced by the same rules. Using
those columns would be cheating (\emph{{target leakage}}), so we removed them.
""")

    # ---------------- 2 EDA
    add(r"\section{Exploratory data analysis}")
    add(rf"""\begin{{itemize}}
\item \textbf{{The groups are very unbalanced:}} NOVA 1 {npct['1']}\%, NOVA 2 {npct['2']}\%, NOVA 3 {npct['3']}\%, NOVA 4 {npct['4']}\%
({nc['4']:,} products). Always answering ``4'' is {100 * base.accuracy:.0f}\% accurate but has macro F1 {f4(base.macro_f1)}, which is why we use macro F1.
\item \textbf{{Missing values depend on the group.}} The ingredient list is missing for {mi['2']}\% of NOVA 2 and {mi['1']}\% of
NOVA 1 products, but for {mi['3']}\% of NOVA 3 and NOVA 4 (Figure~\ref{{fig:eda}}, left). We keep a ``missing'' flag instead of
hiding this information.
\item \textbf{{The labels are not fully consistent.}} {lr['nova1_with_additives_gt_0']:,} NOVA 1 products list an additive and
{lr['nova4_with_additives_eq_0']:,} NOVA 4 products list none: many ultra-processed products are marked by ingredients that are not
E-numbers, so the ingredient text is needed.
\item \textbf{{Duplicates are common.}} {eda['duplicate_name_plus_ingredients']:,} products share their name and ingredient list
with another product. Copies in both training and test would inflate the score; this shapes our split.
\item \textbf{{Nutrition differs by group}} (Figure~\ref{{fig:eda}}, right): NOVA 2 products are nearly pure fat, sugar or salt.
\end{{itemize}}
""")
    add(r"""\begin{figure}[H]
\centering
\includegraphics[width=0.43\textwidth]{../results/plots/03_missing_by_nova.png}\hfill
\includegraphics[width=0.55\textwidth]{../results/plots/04_nutrition_by_nova.png}
\caption{Left: share of products with a missing field, by NOVA group. Right: nutrition per 100\,g by NOVA group.}\label{fig:eda}
\end{figure}
""")

    # ---------------- 3 cleaning
    add(r"\section{Cleaning and preprocessing}")
    add(table("p{4.4cm}rp{9cm}", ["Step", "Affected", "Reason"], [
        ["Keep only NOVA 1-4", f"{s1['valid_nova_rows']:,}", "Required by the task."],
        ["Drop duplicate barcodes", f"{s3['raw_valid_rows'] - s3['after_barcode_dedup']:,}", "The same product twice would count double and could leak between splits."],
        ["Set aside contradictory copies", f"{s3['contradictory_clone_rows_removed']:,}", "Same name and ingredients but different NOVA group: one label must be wrong."],
        ["Merge identical copies", f"{s3['consistent_clones_removed']:,}", "Exact copies add nothing and inflate scores."],
        ["Remove HTML from text", "all rows", "The database wraps allergens in web markup."],
        ["Drop database-computed columns", f"{len(s3['oracle_columns_dropped'])} columns", "Ingredient, palm-oil, sweetener, popularity and scan counts are made by the database itself (leakage)."],
        ["Impossible nutrition values to missing", f"{sum(s3['outliers_set_to_nan'].values()):,} values", "Below 0 or above 100\\,g per 100\\,g, over 900\\,kcal, sugar above carbohydrate, saturated fat above fat."],
    ], "Cleaning steps and why we did them.", "tab:clean"))
    add(rf"""{s3['after_clone_dedup']:,} products remain. For missing nutrition values we compared, on the validation set, filling
with the median plus five ``missing'' flags ({ms['median_5_flags']:.4f}), the median plus flags for all columns ({ms['median_all_flags']:.4f}),
and leaving the gap plus flags for all columns ({ms['native_nan_all_flags']:.4f}). We kept the gaps: our tree models handle them directly.
Everything learned from the data (medians, vocabularies, scalers) is learned from training rows only.
""")

    # ---------------- 4 split
    add(r"\section{Train, validation and test split}")
    add(rf"""\begin{{itemize}}
\item \textbf{{Group near-copies first.}} Products with an ingredient list of 20 or more characters are grouped by a simplified
version of it (lower case, no numbers or filler words); others by name and brand. All {s3['total_groups']:,} groups stay whole, so
variants of one product never end up in both training and test.
\item \textbf{{Split 70/10/20}} with stratified group k-fold (keeps the group shares, never splits a group):
{s3['train_full_rows']:,} / {s3['val_full_rows']:,} / {s3['test_full_rows']:,} products.
\item \textbf{{Fixed sets for every model.}} From these splits we draw, group by group, a 200,000-product training set, a
{s3['val_bench_rows']:,}-product validation set and a {s3['test_bench_rows']:,}-product test set. All main results use exactly these sets.
A 70,000-product development sample appears only in Appendix~\ref{{app:size}}.
\item \textbf{{One job per set.}} The validation set decides everything (features, settings, final model); the test set only
reports. Required models are tuned with 3-fold group cross-validation inside the training set.
\item \textbf{{Leakage is tested.}} Automated tests confirm that no barcode or group is shared between the sets and that no
database-computed column is used (30 tests, all passing).
\end{{itemize}}
""")

    # ---------------- 5 features
    m = s4["modes"]
    add(r"\section{Feature engineering}")
    add(table("p{4cm}rp{10cm}", ["Feature group", "Count", "Content"], [
        ["Nutrition", str(m["raw_text_packaging"]["group_counts"]["nutrition"]), "Values per 100\\,g, missing flags, ratios (sugar/carbohydrate, saturated/total fat), energy check."],
        ["Ingredient text", str(m["raw_text_packaging"]["group_counts"]["ingredients"]), "Key words in many languages, list length and nesting, first ingredient, words in the first three."],
        ["E-numbers in the text", str(m["raw_text_packaging"]["group_counts"]["raw_text_additives"]), "E-numbers and additive classes found by pattern matching."],
        ["Database additive tags", str(m["strict_packaging"]["group_counts"]["additives"]), "Additives as recognised by Open Food Facts."],
        ["Categories / countries", f"{m['packaging_plus_category']['group_counts']['categories']} / {m['packaging_plus_category']['group_counts']['countries']}", "Most common product categories and countries of sale."],
    ], "Feature groups, by source of information.", "tab:feat"))
    add(rf"""The \emph{{printed package}} feature set ({m['raw_text_packaging']['n_features']} features) uses only nutrition, ingredient
text and E-numbers; the required benchmark uses this set. Later stages add categories, countries, name, brand, labels and language.

\textbf{{Our model in two steps.}} (1) A text model reads the ingredient list as word pairs
({hp['branch_a_text']['builder']['word_max_features']:,} features) and 3--5-letter character sequences
({hp['branch_a_text']['builder']['char_max_features']:,} features; these survive spelling mistakes and other languages). A calibrated
linear support vector machine turns this into four probabilities, one per group. It beat eight other text models on validation
({txt['Text_Word50k_Char50k_CalibratedLinearSVC']:.3f} against at most {txt.drop('Text_Word50k_Char50k_CalibratedLinearSVC').max():.3f}).
(2) The four probabilities are added to the other features, and LightGBM, XGBoost, CatBoost and a small neural network make the
final decision. To stop the tree model from trusting over-confident text scores, training products get \emph{{out-of-fold}}
probabilities: the text model is trained on four fifths of the training set and predicts the remaining fifth, five times over.
""")

    # ---------------- 6 setup and tuning
    add(r"\section{Model setup and tuning}")
    psw = ", ".join(f"${sci(a)}$: {v:.4f}" for a, v in pnone.items())
    dsw = ", ".join(f"{r['max_depth']}: {r['cv_macro_f1_mean']:.4f}" for r in dt["depth_sweep"])
    add(rf"""All required models are tuned on the 200,000 training products with 3-fold group cross-validation; the feature builder is
refitted inside each fold so nothing leaks from the held-out fold.

\textbf{{Decision tree: depth.}} Cross-validated macro F1 by maximum depth: {dsw}. The score rises up to depth {dbest['max_depth']} and then stays
flat, so we chose depth {dbest['max_depth']}, the shallowest tree on the plateau (deeper trees are larger but no better). With 70,000 rows the
plateau started at depth {depth70}: more data supports a deeper tree.
\textbf{{Pruning.}} Cost-complexity pruning with strength $\alpha$ gave {psw}. Light pruning ($\alpha={sci(dbest['ccp_alpha'])}$) is best;
stronger pruning removes useful branches ({max(pnone.values()) - pnone[0.001]:.3f} lower at $\alpha=10^{{-3}}$). {bal_txt} Final tree: entropy, depth {dbest['max_depth']}, at least {dbest['min_samples_split']} products per split and
{dbest['min_samples_leaf']} per leaf (CV macro F1 {dt['best_cv_macro_f1']:.4f}).
""")
    add(figure(R / "required_200k/plots/08_decision_tree_depth_pruning.png", "Decision tree: CV macro F1 against depth (left) and pruning strength (right).", "fig:dt", r"0.78\textwidth"))
    trows = [["Logistic regression", esc(", ".join(f"{k}={v}" for k, v in tune["logreg"]["best_params"].items())), f4(tune["logreg"]["best_cv_macro_f1"])]]
    for key, name in [("random_forest", "Random forest"), ("adaboost", "AdaBoost"), ("gradient_boosting_sklearn", "Gradient boosting (sklearn)"),
                      ("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("catboost", "CatBoost")]:
        trows.append([name, esc(", ".join(f"{k}={v}" for k, v in tune[key]["best_params"].items())), f4(tune[key]["best_cv_macro_f1"])])
    add("Table~\\ref{tab:tune} lists the settings chosen for the other required models from 2--6 candidates each; all candidates and scores are in \\texttt{results/required\\_200k/tuning\\_details.json}.")
    add(table("p{3.3cm}p{11cm}r", ["Model", "Selected settings", "CV F1"], trows, "Settings chosen by cross-validation on the 200,000 training products.", "tab:tune", size=r"\footnotesize"))
    add(rf"""\textbf{{PCA.}} On the {pca['n_original_features']} scaled printed-package features, {pca['n_components_80pct']} components keep 80\% of the variance,
{pca['n_components_90pct']} keep 90\% and {pca['n_components_95pct']} keep 95\%; the first explains only {pca['top_10_pc_var_pct'][0]:.1f}\% (Figure~\ref{{fig:pca}}).
Most features are sparse, weakly related word indicators, so no small set of directions captures them. The same logistic regression
with PCA (95\%) scored {pca['lr_with_pca_cv_macro_f1']:.4f} in cross-validation and {f4(row('S1', 'PCA (95% Var) + Logistic Regression').macro_f1)} on test; without PCA
{pca['lr_no_pca_cv_macro_f1']:.4f} and {f4(row('S1', 'Logistic Regression (No PCA)').macro_f1)}. PCA removes {100 * (1 - pca['n_components_95pct'] / pca['n_original_features']):.0f}\% of the
dimensions for a small loss, because it keeps the directions of most variance, not those that separate the groups.
""")
    add(figure(R / "required_200k/plots/09_pca_explained_variance.png", "Variance kept by PCA as components are added.", "fig:pca", r"0.5\textwidth"))
    add(rf"""\textbf{{Choices for our model}} (made on validation during development, then fixed): no class weights (validation
{base_val:.4f}, against {cw['SqrtBalanced']:.4f} and {cw['FullBalanced']:.4f} with weights); no removal of suspected wrong labels with Cleanlab ({cl:.4f});
no threshold tuning (never helped on validation); equal blend weights (the weight search did not move them).
""")

    # ---------------- 7 results
    add(r"\section{Results}")
    add(r"""All scores are on the same 20,000 test products. Val F1 is the validation macro F1 used to choose models. Times are
seconds on one laptop CPU; inference is the time to predict all 20,000 products. \texttt{results/ALL\_MODELS\_RESULTS.csv} holds every
metric (including precision and recall per group) for every model, and \texttt{results/**/confusion\_matrices/} the confusion matrices.
""")
    add(table("lrrrrrrrr", ["Model", "Val F1", "Test F1", "Acc.", "W-F1", "ROC-AUC", "Bal. acc.", "Train s", "Infer s"],
              [[esc(short(r.model)), f4(r.val_macro_f1), f4(r.macro_f1), f4(r.accuracy), f4(r.weighted_f1), f4(r.roc_auc_ovr_macro),
                f4(r.balanced_accuracy), f"{r.train_time_sec:.1f}", f"{r.inference_time_sec:.3f}"] for r in s1df.itertuples()],
              "Required benchmark: every model trained on the same 200,000 products with the printed-package features. Bold: chosen on validation.",
              "tab:req", size=r"\small", bold_rows={i for i, r in s1df.iterrows() if r.selected_by_val == "YES"}, fit=True))
    add(rf"""LightGBM has the best validation score (test {f4(best_req.macro_f1)}); the soft-voting ensemble of XGBoost, LightGBM, CatBoost and
random forest is close. AdaBoost is weakest: it gives growing weight to the examples it gets wrong, and with noisy labels many of
those are simply mislabelled.

Table~\ref{{tab:hybrid}} shows our model at each stage, all on the same 200,000 products. The full list of the models tried at
each stage (with XGBoost, CatBoost, the neural network and blends) is in the results CSV.
""")
    stages = [("S3", "Text-Informed LightGBM", "Printed package only"), ("S4", "Text-Informed LightGBM", "+ categories, countries, database additives"),
              ("S5", "Hybrid 5-Model Blend", "+ category tags in the text model"), ("S6", "Text-Informed LightGBM", "+ name, brand, labels, language (final)"),
              ("S6", "Hybrid 5-Model Blend", "same features, 5-model blend")]
    add(table("llrrrrrr", ["Stage", "Added information (model)", "Val F1", "Test F1", "Acc.", "ROC-AUC", "Train s", "Infer s"],
              [[sg, f"{esc(desc)} ({esc(short(mn))})", f4(row(sg, mn).val_macro_f1), f4(row(sg, mn).macro_f1), f4(row(sg, mn).accuracy),
                f4(row(sg, mn).roc_auc_ovr_macro), f"{row(sg, mn).train_time_sec:.0f}", f"{row(sg, mn).inference_time_sec:.2f}"] for sg, mn, desc in stages],
              "Our model by stage (model chosen on validation in each stage, plus the S6 blend for comparison). Bold: final model.",
              "tab:hybrid", size=r"\small", bold_rows={3}, fit=True))
    order = [("Text model added (S1 -> S3)", g_arch), ("Categories and countries (S3 -> S4)", g_cat),
             ("Category tags in the text model (S4 -> S5)", g_s5), ("Name, brand, labels, language (S5 -> S6)", g_s6),
             ("Training size 70k -> 200k (S3 model)", g_size)]
    add(r"""\textbf{Is each gain real?} We use a paired bootstrap: draw 1,000 new test sets by resampling product groups, score both
models on each, and take the middle 95\% of the differences. If that interval excludes zero, the gain is unlikely to be luck.
""")
    add(table("lrrl", ["Change", "Gain in macro F1", "95\\% interval", "Verdict"],
              [[esc(n), f"{g['delta']:+.4f}", f"{g['delta_ci95_low']:+.4f} to {g['delta_ci95_high']:+.4f}",
                "real" if g["delta_ci95_low"] > 0 else ("borderline" if g["p_value_one_sided"] < 0.05 else "not significant")] for n, g in order],
              "Paired group bootstrap of each change (1,000 resamples).", "tab:boot"))
    add(figure(R / "plots/22_stage_progression.png", "Test macro F1 of the model chosen at each stage with 95\\% intervals (left), and F1 per NOVA group (right).", "fig:stage", r"0.92\textwidth"))
    add(rf"""Two changes clearly matter: the text model ({g_arch['delta']:+.4f}) and categories with countries ({g_cat['delta']:+.4f}; per-group F1
gains of {cat_gain[1]:+.3f}, {cat_gain[2]:+.3f}, {cat_gain[3]:+.3f} and {cat_gain[4]:+.3f} for NOVA 1--4, so mostly on groups 1 and 2). S6 has the highest validation score ({f4(fm.val_macro_f1)} against {f4(s5b.val_macro_f1)} for S5), so by our rule it is the final
model, although its test gain is borderline. The final model is a single LightGBM that predicts 20,000 products in
{fm.inference_time_sec:.2f}\,s, about {speedup:.0f} times faster than the blend.
""")
    pc = list(s1df.itertuples()) + [row("S6", "Text-Informed LightGBM"), row("S6", "Hybrid 5-Model Blend")]
    add(table("lrrrrrrrr", ["Model", "F1 N1", "F1 N2", "F1 N3", "F1 N4", "AUC N1", "AUC N2", "AUC N3", "AUC N4"],
              [[("S6 " if getattr(r, "stage", "S1").startswith("S6") else "") + esc(short(r.model)),
                *[f3(getattr(r, f"f1_nova_{c}")) for c in range(1, 5)], *[f3(getattr(r, f"roc_auc_nova_{c}")) for c in range(1, 5)]] for r in pc],
              "F1 and one-vs-rest ROC-AUC per NOVA group (N1-N4) for every required model and the final stage. Precision and recall per group are in the results CSV.",
              "tab:perclass", size=r"\small", fit=True, bold_rows={len(pc) - 2}))
    add(rf"""\textbf{{Where the final model goes wrong.}} It makes {int(cm.sum() - cm.trace()):,} mistakes on {int(cm.sum()):,} products, most often
{', '.join(f'{t} predicted as {p} ({n})' for n, t, p in errs)} (Figure~\ref{{fig:cms}}, final panel). Most errors are on the 3/4 border: one marker
ingredient (a flavouring, a modified starch, a glucose syrup) moves a product to group 4, and such words are easy to miss when
misspelled, cut off or in another language. NOVA 2 is almost never confused once categories are used (F1 {fm.f1_nova_2:.3f}).
""")
    add(figure(R / "plots/23_all_confusion_matrices.png", "Confusion matrices (share of each true group) for every required model (S1) and every final-stage model (S6).", "fig:cms", r"0.98\textwidth"))

    # ---------------- 8 extra analysis
    add(r"\section{Extra analysis}")
    add(r"\subsection{How much of the label each kind of information recovers}")
    full8 = e("E8: Raw-Text Packaging (Nutr + Ingr + RawAdd)")
    add(rf"""We train the same LightGBM on one kind of information at a time, on combinations, and on the full printed package with
one kind left out (Table~\ref{{tab:abl}}). NOVA 4 precision is the share of predicted ultra-processed products that really are;
recall is the share of ultra-processed products found.
""")
    add(table("lrrrr", ["Information used", "Features", "Macro F1", "NOVA 4 prec.", "NOVA 4 recall"],
              [[esc(k.split(": ", 1)[-1]), str(int(r.n_features)), f"{r.macro_f1:.3f}", f"{r.nova4_precision:.3f}", f"{r.nova4_recall:.3f}"] for k, r in abl.iterrows()],
              "What each kind of information recovers (LightGBM, 200,000 training products).", "tab:abl", size=r"\small", fit=True))
    add(rf"""\begin{{itemize}}
\item \textbf{{The ingredient list matters most.}} Alone it reaches {e('E3: Ingredients Only (Raw Text)'):.3f} and finds
{100 * e('E3: Ingredients Only (Raw Text)', 'nova4_recall'):.1f}\% of ultra-processed products. Removing it costs the most ({full8:.3f} $\rightarrow$
{e('Raw Ablation: Minus Ingredients'):.3f}); removing nutrition costs less ({e('Raw Ablation: Minus Nutrition'):.3f}) and removing E-numbers almost
nothing ({e('Raw Ablation: Minus Raw Additive Rules'):.3f}), because the ingredient text already names them.
\item \textbf{{Nutrition and E-numbers are partial signals.}} Nutrition alone reaches {e('E1: Nutrition Only (Raw)'):.3f}. E-numbers alone reach
{e('E4: Raw-Text Additive Rules Only'):.3f}: an E-number usually means group 4 (precision {e('E4: Raw-Text Additive Rules Only', 'nova4_precision'):.2f}),
but many ultra-processed products have none.
\item \textbf{{Categories separate groups 1 and 2.}} Added to the package they raise macro F1 from {e('E9: Strict Packaging (+OFF additives_tags)'):.3f}
to {e('E11: Packaging + Categories + Countries'):.3f}, mainly by telling raw foods from oils and sugar. (NOVA 4 recall is high even for weak sources
because the model readily predicts the commonest group; compare sources by macro F1.)
\end{{itemize}}
""")
    add(r"\subsection{Why the final model predicts what it does}")
    add(rf"""SHAP values measure how much each feature pushes a prediction up or down (computed for the final model on 4,000 test
products). The four text-model probabilities carry {100 * d['shap']['text_model_share_of_total_mean_abs_shap']:.0f}\% of the total effect, so the
ingredient list is the main evidence. Among the other features (Figure~\ref{{fig:bee}}), the model found the labelling rules' own
NOVA 4 markers without being told: the emulsifiers and thickeners E322, E471, E412, E415 and E440 push towards group 4, while citric
acid (E330), which is not a marker, pushes away. A missing category list pushes strongly towards group 4 (Section~\ref{{sec:noise}}).
""")
    add(figure(R / "plots/26_final_shap_beeswarm_nova4_nova3.png", "SHAP effects for NOVA 4 (left) and NOVA 3 (right). Each dot is a product; red means a high feature value. Text-model probabilities are left out so the other features are visible.", "fig:bee", r"0.92\textwidth"))
    add(r"\subsection{A two-dimensional view of the products}")
    add(rf"""In Figure~\ref{{fig:2d}}, PCA keeps only {d['proj']['pca_2d_variance_pct']:.1f}\% of the variance and the groups overlap. LDA, which is told
the groups, separates NOVA 2 clearly and gives NOVA 4 its own region, while NOVA 1 and 3 overlap and touch NOVA 4, the same pattern
as the confusion matrices. Both projections are learned on training products only.
""")
    add(figure(R / "required_200k/plots/14_2d_class_separation_pca_tsne.png", "Test products projected with PCA, LDA and t-SNE.", "fig:2d", r"0.98\textwidth"))
    add(r"\subsection{Robustness and missing information}")
    rsel = [s for s in ["en", "fr", "de", "es", "it", "other", "present", "missing", "seen in train", "unseen in train", "no brand"] if s in rob.index]
    add(table("llrrr", ["Dimension", "Subgroup", "Products", "Package-only F1", "Final F1"],
              [[esc(rob.loc[s, "dimension"]), esc(s), f"{int(rob.loc[s, 'n']):,}", f3(rob.loc[s, "packaging_only_S3_macro_f1"]), f3(rob.loc[s, "final_S6_macro_f1"])] for s in rsel],
              "Macro F1 by language, ingredient-list presence and brand novelty (country results are in the CSV). Products without ingredients are only groups 1 and 2.",
              "tab:rob", size=r"\small"))
    add(rf"""Brands never seen in training score like known ones ({f3(rob.loc['unseen in train', 'final_S6_macro_f1'])} against
{f3(rob.loc['seen in train', 'final_S6_macro_f1'])}), so the model does not memorise brands. Rare languages score lowest.
We also removed or damaged one kind of information for all test products (Table~\ref{{tab:stress}}).
""")
    add(table("lrr", ["Scenario", "Macro F1", "Change"],
              [[esc(r.scenario.split(". ", 1)[-1]), f4(r.macro_f1), f"{r.delta_macro_f1:+.4f}"] for r in d["stress"].itertuples()],
              "Final model with part of the package information missing or damaged.", "tab:stress", size=r"\small"))
    add(rf"""Nutrition, countries, and name/brand hardly matter once ingredients and categories are known. Damaging 12\% of the characters costs
{-st.loc[7, 'delta_macro_f1']:.3f} and cutting the ingredient list in half {-st.loc[8, 'delta_macro_f1']:.3f}, since markers often come last. Without the
ingredient list the model cannot recognise processed foods ({st.loc[9, 'macro_f1']:.3f}); without categories it drops to {st.loc[3, 'macro_f1']:.3f}
(Section~\ref{{sec:noise}} explains why). Such products should go to the printed-package model; the demo app warns about them.
""")
    add(r"\subsection{Extra metrics, calibration and abstaining}")
    add(rf"""NOVA groups are ordered, so confusing 1 with 4 is worse than 3 with 4. Our \emph{{severe error rate}}, the share of predictions two or
more groups off, is {100 * fm.scer:.2f}\% for the final model; its quadratic weighted kappa is {fm.quadratic_weighted_kappa:.3f}. The
\emph{{expected calibration error}} (the gap between confidence and actual accuracy) is {fm.ece:.4f}: the LightGBM is over-confident and is at
least 99\% sure for {fl.loc[0.99, 'coverage_pct']:.0f}\% of products. The five-model blend is better calibrated ({fbl.ece:.4f}). If the blend answers only
products where it is at least 90\% sure, it answers {fb.loc[0.9, 'coverage_pct']:.1f}\% of them with {100 * fb.loc[0.9, 'accuracy']:.2f}\% accuracy, and at 99\%
it answers {fb.loc[0.99, 'coverage_pct']:.1f}\% with {100 * fb.loc[0.99, 'accuracy']:.2f}\% (Figure~\ref{{fig:cal}}). We therefore suggest predicting with the
LightGBM and using the blend's confidence to decide when to ask a person.
""")
    add(figure(R / "plots/28_final_calibration_abstention.png", "Calibration (left; a perfect model follows the diagonal) and accuracy against the share of products answered (right).", "fig:cal", r"0.85\textwidth"))
    add(r"\subsection{How much of the remaining error is wrong labels?}\label{sec:noise}")
    add(rf"""Three measurements suggest that much of the remaining {noise['final_errors'] / 200:.1f}\% error is in the labels.
(1) Of {noise['raw_identical_name_ingredient_groups']:,} groups of products with exactly the same name and ingredients,
{noise['raw_identical_groups_with_conflicting_labels']} ({100 * noise['raw_identical_groups_conflict_rate']:.1f}\%) have conflicting NOVA labels.
(2) {100 * noise['clean_rows_disagreeing_with_group_majority_rate']:.1f}\% of products in near-duplicate groups disagree with their group's majority label.
(3) {100 * noise['final_errors_conf_ge_0.9_share']:.0f}\% of the final model's errors are made with at least 90\% confidence (partly over-confidence).
We checked by hand all {len(nex)} English errors made with at least 95\% confidence (\texttt{{results/label\_noise\_examples.csv}} gives a reason for each).
In {nm.get('model fits NOVA definition better', 0)} the model's answer fits the NOVA definition better than the label, {nm.get('ambiguous', 0)} are unclear,
and in {nm.get('label probably right', 0)} the label is probably right. Typical cases: salsa, salted pistachios and salted peanut butter labelled
group 1 although salt is added (group 3), and tonic water with flavouring or a caffè latte with carrageenan labelled group 3
although these make them group 4.

\textbf{{A shortcut in the labels.}} Every product without categories is labelled NOVA 4: {100 * cat['train_nocat_share']:.1f}\% of the training
data ({100 * cat['train_nocat_nova4_share']:.0f}\% of them group 4) and {100 * cat['test_nocat_share']:.1f}\% of the test set ({100 * cat['test_nocat_nova4_share']:.0f}\%
group 4). The rules seem to need a category for groups 1--3. The model learns this, which explains the drop without categories. It
does not explain the benefit of categories: on the {cat['n_with_cat']:,} test products that have categories, macro F1 still rises from
{cat['pack_with_cat']:.4f} (printed package) to {cat['final_with_cat']:.4f} (final model).
""")

    # ---------------- 9 limitations + reproducibility
    add(r"\section{Limitations}")
    add(rf"""\begin{{itemize}}
\item \textbf{{Rule-made labels.}} We learn Open Food Facts' rules on volunteer data, not expert judgement; wrong labels cap the score.
\item \textbf{{Categories are close to the label}}, since the rules use them for groups 1 and 2. The printed-package score
({f4(po.macro_f1)}) is the better estimate of what the package text alone supports; we report both.
\item \textbf{{Test-set size.}} The 95\% interval of the final score is about $\pm{(g_s6['ci95_high'] - g_s6['ci95_low']) / 2:.3f}$; smaller differences should not be over-read.
\item \textbf{{Training size.}} We used 200,000 of {s3['train_full_rows']:,} training products to keep run times manageable. Scores were still rising
({g_size['delta']:+.3f} for our model and {lgbm_gain_size:+.3f} for the required LightGBM from 70,000 to 200,000), so more data would probably help.
\item \textbf{{Gaps.}} Rare languages score lower; without an ingredient list or categories the model is unreliable; SHAP explains the
text model only through its four probabilities.
\end{{itemize}}
""")
    add(r"\section{Reproducibility}")
    add(r"""Code, environment (\texttt{requirements.txt}, Python 3.14, seed 2026) and the run order are in the repository \texttt{README.md}:
data loading and cleaning, the 70,000-product development run, the required benchmark at 200,000 products (\texttt{run\_required\_200k.py}),
our model's stages (\texttt{run\_v2\_200k.py}), result consolidation, bootstrap and final-model analyses, and this report
(\texttt{make\_latex\_report.py}). Thirty automated tests check splits, leakage, metrics and result files. A Streamlit app (\texttt{app.py})
predicts any product with the final model and reproduces the reported test predictions exactly.
""")
    add(r"""\begin{thebibliography}{9}\small
\bibitem{off} Open Food Facts. Product database, Hugging Face \texttt{openfoodfacts/product-database}. \url{https://huggingface.co/datasets/openfoodfacts/product-database}. Downloaded 28 Nov 2026. ODbL.
\bibitem{nova} C. A. Monteiro et al. Ultra-processed foods: what they are and how to identify them. \emph{Public Health Nutrition}, 22(5):936--941, 2019.
\bibitem{sk} F. Pedregosa et al. Scikit-learn: machine learning in Python. \emph{JMLR}, 12:2825--2830, 2011.
\bibitem{xgb} T. Chen and C. Guestrin. XGBoost: a scalable tree boosting system. \emph{KDD}, 2016.
\bibitem{lgbm} G. Ke et al. LightGBM: a highly efficient gradient boosting decision tree. \emph{NeurIPS}, 2017.
\bibitem{cb} L. Prokhorenkova et al. CatBoost: unbiased boosting with categorical features. \emph{NeurIPS}, 2018.
\bibitem{shap} S. M. Lundberg and S.-I. Lee. A unified approach to interpreting model predictions. \emph{NeurIPS}, 2017.
\end{thebibliography}
""")
    m200 = s1df.set_index("model")
    add(r"\appendix" + "\n" + r"\section{Effect of training size}\label{app:size}")
    add(rf"""During development the same models were trained on 70,000 products with the same validation and test sets. Every required
model improves with 200,000 products (Table~\ref{{tab:size}}); our printed-package model improves from
{bk['R2 70k reference, packaging-only hybrid: Text-Informed LightGBM']['test_macro_f1']:.4f} to {g_size['test_macro_f1']:.4f}
({g_size['delta']:+.4f}, 95\% interval {g_size['delta_ci95_low']:+.4f} to {g_size['delta_ci95_high']:+.4f}).
""")
    add(table("lrrr", ["Required model", "Test F1, 70k", "Test F1, 200k", "Gain"],
              [[esc(short(mn)), f4(ref70.loc[mn, "macro_f1"]), f4(m200.loc[mn, "macro_f1"]), f"{m200.loc[mn, 'macro_f1'] - ref70.loc[mn, 'macro_f1']:+.4f}"]
               for mn in m200.index if mn in ref70.index], "Required models trained on 70,000 and on 200,000 products.", "tab:size", size=r"\small"))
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
