"""
Final-report figures built from saved results (no retraining).

  results/plots/22_stage_progression.png      test macro F1 (+95% group-bootstrap CI) per stage + per-class F1
  results/plots/23_all_confusion_matrices.png row-normalised confusion matrices for every S1 + S6 model
  results/plots/24_final_confusion_matrix.png counts + recall for the final validation-selected model (S6)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
P = R / "plots"
# Reference categorical palette, fixed order (slot 1..4 = NOVA 1..4)
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def _cm(path: Path) -> np.ndarray:
    return pd.read_csv(path, index_col=0).to_numpy(dtype=float)


def stage_progression() -> None:
    allr = pd.read_csv(R / "ALL_MODELS_RESULTS.csv")
    boot = pd.read_csv(R / "final_bootstrap_ci.csv")
    main = ["S1", "S3", "S4", "S5", "S6"]  # all trained on the same 200k sample; 70k runs are only a scale reference
    sel = allr[(allr["selected_by_val"] == "YES") & allr["stage"].str[:2].isin(main)]
    sel = sel.set_index(sel["stage"].str[:2]).loc[main].reset_index(drop=True)
    labels = ["S1\nrequired\nbenchmark", "S3\nhybrid\n(+text model)", "S4\n+category\n/country",
              "S5\n+tag text", "S6\n+name/brand\n(final)"]
    # bootstrap rows of the validation-selected model of S2..S6 (S5's selected model is the blend)
    b = boot.set_index("model")
    keys = ["S1 200k required benchmark: LightGBM", "S3 200k packaging-only: Text-Informed LightGBM",
            "S4 200k +category: Text-Informed LightGBM", "S5 200k +category+tag-text: 5-Model Blend",
            "S6 200k +name/brand/labels/lang: Text-Informed LightGBM (FINAL)"]
    b = b[~b.index.duplicated()]
    ci = [(b.loc[k, "ci95_low"], b.loc[k, "ci95_high"]) for k in keys]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1, 1.4]})
    x = np.arange(len(sel))
    y = sel["macro_f1"].to_numpy()
    err = np.array([[0, 0] if c is None else [yv - c[0], c[1] - yv] for yv, c in zip(y, ci)]).T
    a1.errorbar(x, y, yerr=err, fmt="o-", color="#257de0", lw=2, ms=8, capsize=4, ecolor=INK2,
                markeredgecolor="white", markeredgewidth=2)
    for xi, yi in zip(x, y):
        a1.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(9, -12), ha="left", color=INK, fontsize=8.5)
    a1.set_xticks(x, labels, fontsize=7.5)
    a1.set_ylabel("Test macro F1 (20k test_bench)")
    a1.set_ylim(0.89, 0.98)
    a1.set_xlim(-0.3, len(sel) - 0.4)
    a1.grid(axis="y", color=GRID, lw=0.8)
    a1.set_title("Validation-selected model per stage, all trained on 200k\n(error bars: 95% paired group-bootstrap CI)", fontsize=9.5, color=INK, loc="left")

    w = 0.2
    for c in range(4):
        vals = sel[f"f1_nova_{c + 1}"].to_numpy()
        a2.bar(x + (c - 1.5) * w, vals, width=w - 0.02, color=CLASS_COLORS[c], label=f"NOVA {c + 1}",
               edgecolor="white", linewidth=1)
    a2.set_xticks(x, labels, fontsize=7.5)
    a2.set_ylim(0.80, 1.0)
    a2.set_ylabel("Test F1 per class")
    a2.grid(axis="y", color=GRID, lw=0.8)
    a2.set_axisbelow(True)
    a2.legend(ncol=4, frameon=False, loc="upper left", fontsize=8)
    a2.set_title("Per-class F1: categories mainly lift NOVA 1 & 2; NOVA 3 stays hardest", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(P / "22_stage_progression.png", dpi=200)
    plt.close(fig)


def all_confusion_matrices() -> None:
    s1 = [("Majority baseline", "majority_baseline"), ("Decision Tree (tuned)", "decision_tree_tuned"),
          ("Random Forest (tuned)", "random_forest_tuned"), ("LogReg (no PCA)", "logistic_regression_no_pca"),
          ("PCA 95% + LogReg", "pca_95pct_var_plus_logistic_regression"), ("AdaBoost", "adaboost"),
          ("Gradient Boosting (sklearn)", "gradient_boosting_sklearn"), ("XGBoost", "xgboost"),
          ("LightGBM", "lightgbm"), ("CatBoost", "catboost"), ("Soft-voting ensemble", "ensemble_soft-voting")]
    s6dir = R / "v2_200k_extended_metadata_texttags/confusion_matrices"
    s6 = [("S6 Text model (+tags)", "branch_a_text_wordpluschar_calibrated_linearsvc"),
          ("S6 Text-informed LightGBM (FINAL)", "text-informed_lightgbm"), ("S6 Text-informed XGBoost", "text-informed_xgboost"),
          ("S6 Text-informed CatBoost", "text-informed_catboost"), ("S6 Text-informed MLP", "text-informed_pytorch_mlp"),
          ("S6 5-model blend", "hybrid_5-model_blend")]
    items = [(f"S1 {n}", R / "required_200k/confusion_matrices" / f"{f}_cm.csv") for n, f in s1] + [(n, s6dir / f"{f}_cm.csv") for n, f in s6]

    ncol = 6
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.75 * nrow))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, path) in zip(axes.flat, items):
        cm = _cm(path)
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.axis("on")
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.55 else INK)
        mf1 = np.mean([2 * cm[k, k] / (cm[k].sum() + cm[:, k].sum()) if cm[k, k] else 0 for k in range(4)])
        ax.set_title(f"{name}\nmacro F1 {mf1:.3f}", fontsize=7, color=INK)
        ax.set_xticks(range(4), ["1", "2", "3", "4"], fontsize=6.5)
        ax.set_yticks(range(4), ["1", "2", "3", "4"], fontsize=6.5)
    fig.suptitle("Row-normalised test confusion matrices (recall on the diagonal); raw counts in results/**/*_cm.csv",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.supxlabel("predicted NOVA group", fontsize=8.5, color=INK2)
    fig.supylabel("true NOVA group", fontsize=8.5, color=INK2)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(P / "23_all_confusion_matrices.png", dpi=170)
    plt.close(fig)


def final_cm() -> None:
    cm = _cm(R / "v2_200k_extended_metadata_texttags/confusion_matrices/text-informed_lightgbm_cm.csv")
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{int(cm[i, j]):,}\n{norm[i, j]:.1%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(4), [f"NOVA {k}" for k in range(1, 5)], fontsize=8)
    ax.set_yticks(range(4), [f"NOVA {k}" for k in range(1, 5)], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Final model (S6 text-informed LightGBM)\ntest confusion matrix: count / row %", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(P / "24_final_confusion_matrix.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    stage_progression()
    all_confusion_matrices()
    final_cm()
    print("saved plots 22, 23, 24")
