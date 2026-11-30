"""
Consolidate every evaluated model into ONE results table covering all metrics
required by the problem statement (Section 4), on the same 20k test set (test_bench).

Output: results/ALL_MODELS_RESULTS.csv  (+ results/ALL_MODELS_RESULTS.md for quick reading)

Stages (main results, all trained on the same 200k sample):
  S1  Required benchmark (DT, RF, PCA+LR vs LR, AdaBoost, GB, XGB, LGBM, CatBoost, baseline) - 200k train
  S3  V2 hybrid - 200k train, packaging-only (raw_text_packaging)
  S4  V2 hybrid - 200k train, + categories / countries / OFF additive tags
  S5  V2 hybrid - 200k train, S4 + category/country tag bag in the text branch
  S6  V2 hybrid - 200k train, S5 + product name, brand frequency, labels, language (extended_metadata) -> FINAL
Scale reference (70k train): R1 = required benchmark, R2 = packaging-only hybrid (formerly "S2").
The final model is the one with the highest VALIDATION macro F1 within its stage (test never used).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

R = Path("results")
STAGES = [
    # ---- main results: every model trained on the same 200k sample of train_full ----
    ("S1 Required benchmark (200k)", 200_000, R / "required_200k/metrics.csv", R / "required_200k/validation_metrics.csv"),
    ("S3 Hybrid, packaging-only (200k)", 200_000, R / "v2_200k/test_results.csv", R / "v2_200k/val_results.csv"),
    ("S4 Hybrid, +category/country (200k)", 200_000, R / "v2_200k_packaging_plus_category/test_results.csv", R / "v2_200k_packaging_plus_category/val_results.csv"),
    ("S5 Hybrid, +category/country +tag-text (200k)", 200_000, R / "v2_200k_packaging_plus_category_texttags/test_results.csv", R / "v2_200k_packaging_plus_category_texttags/val_results.csv"),
    ("S6 Hybrid, S5 + name/brand/labels/language (200k)", 200_000, R / "v2_200k_extended_metadata_texttags/test_results.csv", R / "v2_200k_extended_metadata_texttags/val_results.csv"),
    # ---- scale reference: the same pipelines trained on 70k (used only to measure the effect of training size) ----
    ("R1 70k reference: required benchmark", 70_000, R / "metrics.csv", R / "validation_metrics.csv"),
    ("R2 70k reference: hybrid, packaging-only", 70_000, R / "v2_experiments/bench_test_results.csv", R / "v2_experiments/bench_val_results.csv"),
]

# Val files of S1/S2 sometimes name a model slightly differently from the test file
VAL_ALIASES = {"Branch A: Text_Word50k_Char50k_CalibratedLinearSVC": "Text_Word50k_Char50k_CalibratedLinearSVC"}

COLS = [
    "stage", "model", "feature_regime", "train_rows", "val_macro_f1", "selected_by_val",
    "macro_f1", "accuracy", "weighted_f1", "roc_auc_ovr_macro",
    *[f"{m}_nova_{c}" for c in range(1, 5) for m in ("precision", "recall", "f1", "roc_auc")],
    "balanced_accuracy", "mcc", "quadratic_weighted_kappa", "brier_score", "ece", "scer",
    "train_time_sec", "inference_time_sec",
]


def main() -> None:
    frames = []
    for stage, n_train, test_p, val_p in STAGES:
        if not test_p.exists():
            print(f"skip (not run yet): {stage}")
            continue
        te = pd.read_csv(test_p)
        va = pd.read_csv(val_p) if val_p.exists() else pd.DataFrame(columns=["model", "macro_f1"])
        val_map = dict(zip(va["model"], va["macro_f1"]))
        te["val_macro_f1"] = [val_map.get(m, val_map.get(VAL_ALIASES.get(m, ""), float("nan"))) for m in te["model"]]
        te["stage"] = stage
        te["train_rows"] = n_train
        best = te["val_macro_f1"].idxmax() if te["val_macro_f1"].notna().any() else None
        te["selected_by_val"] = ""
        if best is not None:
            te.loc[best, "selected_by_val"] = "YES"
        frames.append(te)

    df = pd.concat(frames, ignore_index=True)

    # S2 (70k hybrid) logged 0.0s inference for derived models. A blend's inference cost is the sum
    # of its measured components; the hierarchical model was never timed -> NaN (not a fake 0).
    s2 = df["stage"].str.startswith("R2")
    comp = ["Branch A: Text_Word50k_Char50k_CalibratedLinearSVC", "Text-Informed LightGBM", "Text-Informed XGBoost",
            "Text-Informed CatBoost", "Text-Informed PyTorch MLP"]
    comp_sum = df.loc[s2 & df["model"].isin(comp), "inference_time_sec"].sum()
    df["inference_note"] = ""
    blend_rows = s2 & df["model"].str.startswith("Hybrid 5-Model Blend")
    df.loc[blend_rows, "inference_time_sec"] = comp_sum
    df.loc[blend_rows, "inference_note"] = "sum of 5 component inference times"
    hier = s2 & df["model"].str.startswith("Hierarchical")
    df.loc[hier, "inference_time_sec"] = float("nan")
    df.loc[hier, "inference_note"] = "not measured"
    COLS.append("inference_note")
    for c in COLS:
        if c not in df.columns:
            df[c] = float("nan")
    df = df[COLS]
    df.to_csv(R / "ALL_MODELS_RESULTS.csv", index=False)

    short = df[["stage", "model", "train_rows", "val_macro_f1", "macro_f1", "accuracy", "weighted_f1",
                "roc_auc_ovr_macro", "f1_nova_1", "f1_nova_2", "f1_nova_3", "f1_nova_4",
                "train_time_sec", "inference_time_sec", "selected_by_val"]].copy()
    num = short.select_dtypes("number").columns.drop(["train_rows", "train_time_sec", "inference_time_sec"])
    short[num] = short[num].round(4)
    short["train_time_sec"] = short["train_time_sec"].round(1)
    short["inference_time_sec"] = short["inference_time_sec"].round(2)
    md = ["| " + " | ".join(short.columns) + " |", "|" + "---|" * len(short.columns)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in short.itertuples(index=False)]
    (R / "ALL_MODELS_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(short.to_string(index=False))


if __name__ == "__main__":
    main()
