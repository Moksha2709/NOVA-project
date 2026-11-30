"""
Extra analysis on the FINAL model (no retraining; uses results/demo_model and saved S6 predictions).

1. SHAP (TreeSHAP) of the final text-informed LightGBM            -> results/final_shap_importance.csv, plots 25-26
2. Stress test through the app's raw-input path (src/predict.py)   -> results/final_stress_test.csv, plot 27
3. Abstention + calibration for the final blend and LightGBM       -> results/final_abstention.csv, plot 28
4. Label-noise analysis (raw duplicates, near-duplicate groups,
   high-confidence errors of the final model)                      -> results/label_noise_summary.json,
                                                                      results/label_noise_examples.csv, plot 29
All parts use the FINAL model: the S6 text-informed LightGBM (validation-selected; test macro F1 0.9699). The S6 5-model
blend is shown for comparison in the calibration/abstention part.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, f1_score

from src.preprocessing import NUTRITION_100G_COLS, normalize_text
from src.predict import RAW_COLS, NovaPredictor

R, P, PD = Path("results"), Path("results/plots"), Path("data/processed")
FINAL = R / "v2_200k_extended_metadata_texttags"  # S6 = final stage
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
SEED = 2026


def pretty(name: str) -> str:
    if name.startswith("text_model_p_nova"):
        return f"text model P(NOVA {name[-1]})"
    if name.startswith("cat__"):
        return "category: " + name[5:].replace("en_", "", 1).replace("_", " ")
    if name.startswith("label__"):
        return "label: " + name[7:].replace("en_", "", 1).replace("_", " ")
    if name.startswith("lang__"):
        return "language: " + name[6:]
    if name.startswith("country__"):
        return "country: " + name[9:].replace("en_", "", 1).replace("_", " ")
    if "svd" in name:
        return f"ingredient topic #{name.split('_')[-1]}"
    if name.startswith("add__"):
        return "OFF additive " + name[5:].replace("en_", "")
    return name.replace("_100g", " /100g").replace("_", " ")


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=[1, 2, 3, 4], average="macro", zero_division=0),
            "scer": float(np.mean(np.abs(y - p) >= 2)), **{f"f1_nova_{c}": f1_score(y, p, labels=[c], average="macro", zero_division=0) for c in (1, 2, 3, 4)}}


# ---------------------------------------------------------------- 1. SHAP
def run_shap(model: NovaPredictor, test: pd.DataFrame, y: np.ndarray) -> None:
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(test), 4000, replace=False))
    out = model.predict(test.iloc[idx][[c for c in RAW_COLS if c in test.columns]])
    X = out["X"]
    sv = shap.TreeExplainer(model.lgbm).shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)  # (n, f, 4)
    names = [pretty(f) for f in model.feature_names]
    imp = pd.DataFrame({"feature": names, **{f"NOVA {c}": np.abs(sv[:, :, c - 1]).mean(0) for c in (1, 2, 3, 4)}})
    imp["total"] = imp[[f"NOVA {c}" for c in (1, 2, 3, 4)]].sum(1)
    imp = imp.sort_values("total", ascending=False)
    imp.to_csv(R / "final_shap_importance.csv", index=False)
    text_share = imp[imp.feature.str.startswith("text model")]["total"].sum() / imp["total"].sum()
    json.dump({"text_model_share_of_total_mean_abs_shap": round(float(text_share), 4), "n_explained": len(idx)},
              open(R / "final_shap_summary.json", "w"), indent=2)

    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    left = np.zeros(len(top))
    for c in range(4):
        ax.barh(top["feature"], top[f"NOVA {c + 1}"], left=left, color=CLASS_COLORS[c], label=f"NOVA {c + 1}", edgecolor="white", linewidth=1)
        left += top[f"NOVA {c + 1}"].to_numpy()
    ax.set_xlabel("mean |SHAP| (log-odds), 4,000 test products")
    ax.legend(ncol=4, frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Final model: top 20 features by class (text-model probabilities = {text_share:.0%} of total impact)", loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(P / "25_final_shap_by_class.png", dpi=200)
    plt.close(fig)

    # beeswarm for NOVA 4 and NOVA 3 without the 4 text-probability features (they dominate and hide the rest)
    keep = [i for i, f in enumerate(model.feature_names) if not f.startswith("text_model_p")]
    fig = plt.figure(figsize=(13, 6.5))
    for k, cls in enumerate((4, 3)):
        ax = fig.add_subplot(1, 2, k + 1)
        plt.sca(ax)
        shap.summary_plot(sv[:, keep, cls - 1], X[:, keep], feature_names=[names[i] for i in keep], max_display=14,
                          show=False, plot_size=None, color_bar=(k == 1))
        ax.set_title(f"NOVA {cls}: direction of the package-feature effects", fontsize=9.5, loc="left")
        ax.set_xlabel("SHAP value (log-odds)")
    fig.tight_layout()
    fig.savefig(P / "26_final_shap_beeswarm_nova4_nova3.png", dpi=170)
    plt.close(fig)
    print(f"SHAP done; text-model share of impact {text_share:.1%}")


# ---------------------------------------------------------------- 2. stress test
E_RE = re.compile(r"\be[\s-]?\d{3}[a-z]?\b", re.IGNORECASE)


def run_stress(model: NovaPredictor, test: pd.DataFrame, y: np.ndarray) -> None:
    raw = test[[c for c in RAW_COLS if c in test.columns]].copy()
    rng = np.random.default_rng(SEED)

    def drop_chars(s, rate=0.12):
        if not isinstance(s, str) or not s:
            return s
        keep = rng.random(len(s)) >= rate
        return "".join(ch for ch, k in zip(s, keep) if k)

    def first_half(s):
        if not isinstance(s, str) or not s:
            return s
        items = s.split(",")
        return ",".join(items[: max(1, len(items) // 2)])

    empty = [[] for _ in range(len(raw))]
    scen = {
        "1. Intact package information": raw,
        "2. Nutrition table missing": raw.assign(**{c: np.nan for c in NUTRITION_100G_COLS}),
        "3. Categories missing": raw.assign(categories_tags=empty),
        "4. Countries missing": raw.assign(countries_tags=empty),
        "5. Categories and countries missing": raw.assign(categories_tags=empty, countries_tags=empty),
        "6. E-numbers removed (text and additive tags)": raw.assign(ingredients_text=raw["ingredients_text"].map(lambda s: E_RE.sub(" ", s) if isinstance(s, str) else s), additives_tags=empty),
        "7. OCR noise (12% characters dropped)": raw.assign(ingredients_text=raw["ingredients_text"].map(drop_chars)),
        "8. Ingredient list cut to first half": raw.assign(ingredients_text=raw["ingredients_text"].map(first_half)),
        "9. Ingredient list missing": raw.assign(ingredients_text=None, additives_tags=empty),
        "10. Ingredients, categories and countries missing": raw.assign(ingredients_text=None, additives_tags=empty, categories_tags=empty, countries_tags=empty),
        "11. Name, brand, labels and language missing": raw.assign(product_name=None, brands=None, labels_tags=empty, lang=None),
    }
    rows = []
    for name, df in scen.items():
        pred = model.predict(df)["pred"]
        rows.append({"scenario": name, **metrics(y, pred)})
        print(f"  {name:52s} macro F1 {rows[-1]['macro_f1']:.4f}")
    out = pd.DataFrame(rows)
    out["delta_macro_f1"] = out["macro_f1"] - out["macro_f1"].iloc[0]
    out.to_csv(R / "final_stress_test.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    d = out.iloc[::-1]
    ax.barh(d["scenario"], d["macro_f1"], color=["#257de0" if i else "#6a4ce2" for i in range(len(d))][::-1], height=0.6)
    for yv, v in enumerate(d["macro_f1"]):
        ax.text(v + 0.005, yv, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("test macro F1 (final LightGBM, 20,000 products)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("What happens when part of the package information is missing?", loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(P / "27_final_stress_test.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. abstention + calibration
def ece(y, proba, bins=10):
    conf, pred = proba.max(1), proba.argmax(1) + 1
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    rows = []
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf <= edges[i + 1]) if i == bins - 1 else (conf < edges[i + 1]))
        if m.any():
            acc, cf = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            tot += m.mean() * abs(acc - cf)
            rows.append((cf, acc, int(m.sum())))
    return tot, rows


def run_abstention(y: np.ndarray) -> None:
    z = np.load(FINAL / "test_predictions_and_probas.npz")
    models = {"text-informed LightGBM (final)": z["p_lgbm_test"], "5-model blend": z["p_blend_test"]}
    rows = []
    for name, pr in models.items():
        conf, pred = pr.max(1), pr.argmax(1) + 1
        for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
            m = conf >= t
            rows.append({"model": name, "confidence_threshold": t, "coverage_pct": 100 * m.mean(), "n_kept": int(m.sum()),
                         **{k: v for k, v in metrics(y[m], pred[m]).items() if k in ("accuracy", "macro_f1", "scer")}})
    out = pd.DataFrame(rows)
    out.to_csv(R / "final_abstention.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for (name, pr), col in zip(models.items(), ["#257de0", "#f47230"]):
        e, rel = ece(y, pr)
        cf, ac, _ = zip(*rel)
        a1.plot(cf, ac, "o-", color=col, lw=2, ms=6, label=f"{name} (ECE {e:.4f})")
        d = out[out.model == name]
        a2.plot(d["coverage_pct"], 100 * d["accuracy"], "o-", color=col, lw=2, ms=6, label=name)
    a1.plot([0, 1], [0, 1], "--", color=INK2, lw=1, label="perfect calibration")
    a1.set_xlabel("mean confidence in bin")
    a1.set_ylabel("accuracy in bin")
    a1.legend(frameon=False, fontsize=8)
    a1.set_title("Reliability (10 bins)", loc="left", fontsize=9.5)
    a2.invert_xaxis()
    a2.set_xlabel("coverage: % of products the model answers")
    a2.set_ylabel("accuracy on answered products (%)")
    a2.legend(frameon=False, fontsize=8)
    a2.set_title("Abstaining on low-confidence products", loc="left", fontsize=9.5)
    for a in (a1, a2):
        a.grid(color=GRID)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(P / "28_final_calibration_abstention.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 4. label noise
def run_label_noise(test: pd.DataFrame, y: np.ndarray) -> None:
    summary: dict = {}
    # (a) raw data: identical (name, ingredients) products -> how often do their labels disagree?
    raw = pd.read_parquet(PD / "nova_valid_products.parquet", columns=["code", "nova_group", "product_name", "ingredients_text"])
    raw = raw.drop_duplicates("code")
    raw["n"] = normalize_text(raw["product_name"])
    raw["i"] = normalize_text(raw["ingredients_text"])
    raw = raw[(raw["n"] != "") & (raw["i"] != "")]
    g = raw.groupby(["n", "i"])["nova_group"]
    size, nun = g.transform("size"), g.transform("nunique")
    dup = raw[size >= 2]
    grp = dup.groupby(["n", "i"])["nova_group"].agg(["nunique", "size"])
    summary["raw_identical_name_ingredient_groups"] = int(len(grp))
    summary["raw_identical_groups_with_conflicting_labels"] = int((grp["nunique"] > 1).sum())
    summary["raw_identical_groups_conflict_rate"] = round(float((grp["nunique"] > 1).mean()), 4)

    # (b) clean data: near-duplicate groups (same ingredient skeleton) -> label agreement
    cols = ["nova_group", "split_group_id", "ingr_skeleton"]
    clean = pd.concat([pd.read_parquet(PD / f"{s}_full.parquet", columns=cols) for s in ("train", "val", "test")])
    clean = clean[clean["ingr_skeleton"].str.len() >= 20]
    gg = clean.groupby("split_group_id")["nova_group"]
    stats = pd.DataFrame({"size": gg.size(), "nunique": gg.nunique(), "majority": gg.agg(lambda s: s.value_counts().iloc[0])})
    multi = stats[stats["size"] >= 2]
    summary["clean_skeleton_groups_size_ge2"] = int(len(multi))
    summary["clean_skeleton_groups_mixed_label_rate"] = round(float((multi["nunique"] > 1).mean()), 4)
    summary["clean_rows_disagreeing_with_group_majority_rate"] = round(float(1 - multi["majority"].sum() / multi["size"].sum()), 4)

    # (c) final model errors made with high confidence
    z = np.load(FINAL / "test_predictions_and_probas.npz")
    pr = z["p_lgbm_test"]
    conf, pred = pr.max(1), pr.argmax(1) + 1
    err = pred != y
    summary["final_errors"] = int(err.sum())
    for t in (0.9, 0.99):
        summary[f"final_errors_conf_ge_{t}"] = int((err & (conf >= t)).sum())
    summary["final_errors_conf_ge_0.9_share"] = round(float((err & (conf >= 0.9)).sum() / err.sum()), 4)
    hi = test[err & (conf >= 0.95)].assign(label=y[err & (conf >= 0.95)], predicted=pred[err & (conf >= 0.95)],
                                             confidence=conf[err & (conf >= 0.95)])
    pair = hi.groupby(["label", "predicted"]).size().sort_values(ascending=False)
    summary["high_conf_error_pairs"] = {f"{a}->{b}": int(n) for (a, b), n in pair.items()}
    ex = hi[hi["ingredients_text"].fillna("").str.len().between(3, 160) & (hi["lang"] == "en")]
    ex = ex.sample(min(40, len(ex)), random_state=SEED).sort_values(["label", "predicted"])
    ex = ex[["product_name", "ingredients_text", "label", "predicted", "confidence"]]
    prev_path = R / "label_noise_examples.csv"
    if prev_path.exists():  # keep the team's manual assessment of each example across re-runs
        prev = pd.read_csv(prev_path)
        if "team_assessment" in prev.columns:
            keys = ["product_name", "ingredients_text", "label", "predicted"]
            ex = ex.merge(prev[keys + ["team_assessment", "reason"]], on=keys, how="left")
    ex.to_csv(prev_path, index=False)
    json.dump(summary, open(R / "label_noise_summary.json", "w"), indent=2)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    bins = np.linspace(0.25, 1, 16)
    a1.hist(conf[~err], bins=bins, color="#257de0", alpha=0.85, label="correct", density=True)
    a1.hist(conf[err], bins=bins, color="#f47230", alpha=0.85, label="errors", density=True)
    a1.set_xlabel("final model confidence")
    a1.set_ylabel("density")
    a1.legend(frameon=False)
    a1.set_title(f"{summary['final_errors_conf_ge_0.9_share']:.0%} of errors are made with confidence >= 0.9", loc="left", fontsize=9.5)
    labels = list(summary["high_conf_error_pairs"].keys())[:6]
    vals = [summary["high_conf_error_pairs"][k] for k in labels]
    a2.barh([f"label {k.split('->')[0]} -> model {k.split('->')[1]}" for k in labels][::-1], vals[::-1], color="#f47230", height=0.6)
    for yv, v in enumerate(vals[::-1]):
        a2.text(v + 0.5, yv, str(v), va="center", fontsize=8)
    a2.set_xlabel("errors with confidence >= 0.95")
    a2.set_title("Confident disagreements with the label (label-noise candidates)", loc="left", fontsize=9.5)
    for a in (a1, a2):
        a.grid(axis="x", color=GRID)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(P / "29_label_noise.png", dpi=200)
    plt.close(fig)
    print(json.dumps(summary, indent=1))


def main() -> None:
    test = pd.read_parquet(PD / "test_bench.parquet")
    y = test["nova_group"].to_numpy()
    model = NovaPredictor()
    run_shap(model, test, y)
    run_stress(model, test, y)
    run_abstention(y)
    run_label_noise(test, y)


if __name__ == "__main__":
    main()
