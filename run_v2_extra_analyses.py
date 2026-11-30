"""
Phase 9 Extra Analysis & Statistical Reliability Suite (70k Benchmark).

Computes and plots:
  1. Simulated Missingness & Text-Corruption Robustness (without re-fitting)
  2. Paired Group-Block Bootstrap 95% CIs (B=1000 resamples by split_group_id)
     comparing Round-2 Baseline vs V2 Hybrid Models on identical 20k test_bench
  3. Calibration, Reliability, ECE, SCER, and Confidence-Coverage Abstention Curve
  4. Saves summary CSV/JSONs and plots 19, 20, 21 into results/plots/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC

from src.evaluation import NOVA_CLASSES, evaluate_predictions, expected_calibration_error, multiclass_brier_score
from src.hybrid_pipeline import EnhancedStructuredExtractor, SparseTextFeatureBuilder

sns.set_theme(style="whitegrid", context="notebook")

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
V2_DIR = RESULTS_DIR / "v2_experiments"
PLOTS_DIR = RESULTS_DIR / "plots"
SEED = 2026


def paired_group_bootstrap(
    y_true: np.ndarray,
    groups: np.ndarray,
    preds_base: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    n_boot: int = 1000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Cluster/group-block bootstrap (resampling split_group_id with replacement)."""
    rng = np.random.default_rng(seed)
    # Build index lookup per group for fast vectorized resampling
    order = np.argsort(groups)
    sorted_groups = groups[order]
    uniq_groups, start_idx, counts = np.unique(sorted_groups, return_index=True, return_counts=True)
    n_groups = len(uniq_groups)
    group_slices = [order[s : s + c] for s, c in zip(start_idx, counts)]

    point_base = float(f1_score(y_true, preds_base, labels=NOVA_CLASSES, average="macro", zero_division=0))
    boot_scores: dict[str, list[float]] = {"Baseline": []}
    boot_deltas: dict[str, list[float]] = {m: [] for m in preds_dict}
    for m in preds_dict:
        boot_scores[m] = []

    for _ in range(n_boot):
        chosen = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_slices[g] for g in chosen])
        yb = y_true[idx]
        fb = float(f1_score(yb, preds_base[idx], labels=NOVA_CLASSES, average="macro", zero_division=0))
        boot_scores["Baseline"].append(fb)
        for m, pm in preds_dict.items():
            fm = float(f1_score(yb, pm[idx], labels=NOVA_CLASSES, average="macro", zero_division=0))
            boot_scores[m].append(fm)
            boot_deltas[m].append(fm - fb)

    rows = [
        {
            "model": "Round-2 Baseline (Val-Selected Ensemble)",
            "point_macro_f1": round(point_base, 5),
            "ci95_low": round(float(np.percentile(boot_scores["Baseline"], 2.5)), 5),
            "ci95_high": round(float(np.percentile(boot_scores["Baseline"], 97.5)), 5),
            "delta_vs_baseline": 0.0,
            "delta_ci95_low": 0.0,
            "delta_ci95_high": 0.0,
            "p_value_vs_baseline": 1.0,
        }
    ]
    for m, pm in preds_dict.items():
        pt = float(f1_score(y_true, pm, labels=NOVA_CLASSES, average="macro", zero_division=0))
        deltas = np.asarray(boot_deltas[m])
        # Two-sided bootstrap p-value against delta <= 0
        p_val = float(np.mean(deltas <= 0.0))
        rows.append(
            {
                "model": m,
                "point_macro_f1": round(pt, 5),
                "ci95_low": round(float(np.percentile(boot_scores[m], 2.5)), 5),
                "ci95_high": round(float(np.percentile(boot_scores[m], 97.5)), 5),
                "delta_vs_baseline": round(pt - point_base, 5),
                "delta_ci95_low": round(float(np.percentile(deltas, 2.5)), 5),
                "delta_ci95_high": round(float(np.percentile(deltas, 97.5)), 5),
                "p_value_vs_baseline": round(p_val, 5),
            }
        )
    return pd.DataFrame(rows)


def _corrupt_text_series(s: pd.Series, seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    out = []
    for txt in s.fillna("").astype(str):
        if len(txt) < 6:
            out.append(txt)
            continue
        chars = list(txt)
        n_drop = max(1, int(0.12 * len(chars)))
        drop_idx = set(rng.choice(len(chars), size=min(n_drop, len(chars) - 2), replace=False).tolist())
        out.append("".join(ch for i, ch in enumerate(chars) if i not in drop_idx))
    return pd.Series(out, index=s.index)


def run_simulated_missingness(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Train winning Text-Informed LightGBM once on train_bench, then test controlled perturbations on test_bench."""
    print("  Fitting Branch A + Text-Informed LightGBM for missingness stress tests...", flush=True)
    tb = SparseTextFeatureBuilder(word_max_features=50_000, char_max_features=50_000).fit(train_raw)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = train_raw["split_group_id"].to_numpy()
    text_oof = np.zeros((len(y_train), 4), dtype=np.float32)
    for tr_i, va_i in sgkf.split(train_raw, y_train, groups):
        tb_f = SparseTextFeatureBuilder(word_max_features=50_000, char_max_features=50_000).fit(train_raw.iloc[tr_i])
        clf_f = CalibratedClassifierCV(LinearSVC(C=0.5, random_state=SEED), cv=3, method="sigmoid")
        clf_f.fit(tb_f.transform(train_raw.iloc[tr_i]), y_train[tr_i])
        text_oof[va_i] = clf_f.predict_proba(tb_f.transform(train_raw.iloc[va_i])).astype(np.float32)

    clf_text_full = CalibratedClassifierCV(LinearSVC(C=0.5, random_state=SEED), cv=3, method="sigmoid")
    clf_text_full.fit(tb.transform(train_raw), y_train)

    struct_ext = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", missing_strategy="native_nan_all_flags", svd_components=48, seed=SEED)
    X_tr = np.hstack([struct_ext.fit_transform(train_raw), text_oof]).astype(np.float32)
    lgbm = LGBMClassifier(n_estimators=450, num_leaves=127, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=0.5, min_child_samples=20, random_state=SEED, n_jobs=8, verbose=-1)
    lgbm.fit(X_tr, y_train)

    def _eval_perturbed(scenario: str, df_mod: pd.DataFrame) -> dict[str, Any]:
        p_txt = clf_text_full.predict_proba(tb.transform(df_mod)).astype(np.float32)
        X_te = np.hstack([struct_ext.transform(df_mod), p_txt]).astype(np.float32)
        pr = lgbm.predict_proba(X_te)
        yp = pr.argmax(axis=1) + 1
        res = evaluate_predictions(scenario, y_test, yp, pr, 0.0, 0.0, classes=NOVA_CLASSES, feature_regime="missingness_stress")
        return {
            "scenario": scenario,
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "nova1_f1": res["f1_nova_1"],
            "nova2_f1": res["f1_nova_2"],
            "nova3_f1": res["f1_nova_3"],
            "nova4_f1": res["f1_nova_4"],
            "scer": res["scer"],
        }

    rows = [_eval_perturbed("1. Intact Raw-Text Packaging (Baseline)", test_raw.copy())]

    # S2: Drop nutrition
    df_no_nutr = test_raw.copy()
    for c in ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "carbohydrates_100g", "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g", "sodium_100g"]:
        df_no_nutr[c] = np.nan
    df_no_nutr["has_nutrition"] = 0
    rows.append(_eval_perturbed("2. Nutrition Completely Missing", df_no_nutr))

    # S3: Mask raw E-numbers in ingredients text
    df_no_enum = test_raw.copy()
    df_no_enum["ingredients_text_clean"] = df_no_enum["ingredients_text_clean"].str.replace(r"\be\s?[1-9]\d{2,3}[a-z]?\b", " ", regex=True)
    rows.append(_eval_perturbed("3. Raw E-Numbers Masked", df_no_enum))

    # S4: Truncate ingredients text to first 50%
    df_trunc = test_raw.copy()
    df_trunc["ingredients_text_clean"] = df_trunc["ingredients_text_clean"].map(lambda s: s[: max(0, len(s) // 2)] if isinstance(s, str) else "")
    rows.append(_eval_perturbed("4. Ingredients Truncated (First 50%)", df_trunc))

    # S5: Corrupted OCR (~12% character dropout in ingredients)
    df_ocr = test_raw.copy()
    df_ocr["ingredients_text_clean"] = _corrupt_text_series(df_ocr["ingredients_text_clean"], seed=SEED)
    rows.append(_eval_perturbed("5. OCR Noise (12% Char Dropout)", df_ocr))

    # S6: Ingredients missing (product name fallback available)
    df_no_ing_fb = test_raw.copy()
    df_no_ing_fb["ingredients_text_clean"] = ""
    df_no_ing_fb["has_ingredients_text"] = 0
    rows.append(_eval_perturbed("6. Ingredients Missing (Name Fallback Kept)", df_no_ing_fb))

    # S7: Both ingredients & fallback removed (nutrition only effectively)
    df_nutr_only = df_no_ing_fb.copy()
    df_nutr_only["product_name_clean"] = ""
    df_nutr_only["generic_name_clean"] = ""
    rows.append(_eval_perturbed("7. All Text Missing (Nutrition Only)", df_nutr_only))

    out_df = pd.DataFrame(rows)
    base_f1 = float(out_df.iloc[0]["macro_f1"])
    out_df["delta_macro_f1"] = out_df["macro_f1"] - base_f1
    return out_df


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PHASE 9: EXTRA ANALYSES & STATISTICAL RELIABILITY")
    print("=" * 65, flush=True)

    train_raw = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")
    test_raw = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet")
    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)

    npz = np.load(V2_DIR / "test_predictions_and_probas.npz", allow_pickle=False)
    y_test = npz["y_test"]
    y_val = npz["y_val"]
    test_groups = npz["test_groups"]

    # 1. Load Round-2 Baseline model on exact same test_bench
    old_model = joblib.load(RESULTS_DIR / "best_model" / "best_benchmark_model.joblib")
    old_ext = joblib.load(RESULTS_DIR / "best_model" / "raw_text_feature_extractor.joblib")
    X_te_old = old_ext.transform(test_raw)
    if isinstance(X_te_old, pd.DataFrame):
        X_te_old = X_te_old.to_numpy(dtype=np.float32)
    old_preds = np.asarray(old_model.predict(X_te_old)).ravel().astype(int)
    old_proba = np.asarray(old_model.predict_proba(X_te_old), dtype=float)

    # 2. Paired Group-Block Bootstrap (B=1000)
    print("[1/4] Running Paired Group-Block Bootstrap (B=1000)...", flush=True)
    preds_map = {
        "Branch A: Word+Char LinearSVC": npz["p_text_test"].argmax(axis=1) + 1,
        "Branch B: Enhanced Struct LightGBM": npz["p_lgbm_struct_test"].argmax(axis=1) + 1,
        "Hybrid Soft-Voting (Text+Struct LGBM)": npz["p_hybrid_soft_test"].argmax(axis=1) + 1,
        "Text-Informed LightGBM": npz["p_lgbm_inf_test"].argmax(axis=1) + 1,
        "Text-Informed XGBoost": npz["p_xgb_inf_test"].argmax(axis=1) + 1,
        "Hybrid 5-Model Blend (Selected)": npz["p_ens5_test"].argmax(axis=1) + 1,
    }
    boot_df = paired_group_bootstrap(y_test, test_groups, old_preds, preds_map, n_boot=1000, seed=SEED)
    boot_df.to_csv(V2_DIR / "paired_bootstrap_ci.csv", index=False)
    print(boot_df.to_string(index=False), flush=True)

    # 3. Calibration, ECE & Confidence-Coverage Abstention Curve
    print("\n[2/4] Computing Calibration & Confidence-Coverage Abstention Curve...", flush=True)
    p_blend = npz["p_ens5_test"]
    p_lgbm_inf = npz["p_lgbm_inf_test"]
    conf_blend = p_blend.max(axis=1)
    pred_blend = p_blend.argmax(axis=1) + 1

    abstain_rows = []
    for thr in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]:
        mask = conf_blend >= thr
        cov = float(mask.mean())
        if mask.sum() < 20:
            continue
        yt_m = y_test[mask]
        yp_m = pred_blend[mask]
        abstain_rows.append(
            {
                "confidence_threshold": thr,
                "coverage_pct": round(100.0 * cov, 2),
                "n_retained": int(mask.sum()),
                "accuracy": round(float(accuracy_score(yt_m, yp_m)), 4),
                "macro_f1": round(float(f1_score(yt_m, yp_m, labels=NOVA_CLASSES, average="macro", zero_division=0)), 4),
                "scer": round(float(np.mean(np.abs(yt_m - yp_m) >= 2)), 4),
            }
        )
    abstain_df = pd.DataFrame(abstain_rows)
    abstain_df.to_csv(V2_DIR / "abstention_coverage.csv", index=False)
    print(abstain_df.to_string(index=False), flush=True)

    # Plot 20: Calibration + Abstention Risk-Coverage
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    y_bin = label_binarize(y_test, classes=NOVA_CLASSES)
    cls_colors = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    for i, cls in enumerate(NOVA_CLASSES):
        pt, pp = calibration_curve(y_bin[:, i], p_blend[:, i], n_bins=10, strategy="uniform")
        axes[0].plot(pp, pt, marker="o", color=cls_colors[i], label=f"NOVA {cls}", linewidth=1.8)
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect")
    ece_b = expected_calibration_error(y_test, p_blend)
    brier_b = multiclass_brier_score(y_test, p_blend, NOVA_CLASSES)
    axes[0].set_title(f"Hybrid 5-Model Calibration\n(ECE={ece_b:.4f}, Brier={brier_b:.4f})", fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Positive Fraction")
    axes[0].legend(fontsize=8.5)

    axes[1].hist(conf_blend[pred_blend == y_test], bins=25, alpha=0.65, label="Correct", color="#2a9d8f", density=True)
    axes[1].hist(conf_blend[pred_blend != y_test], bins=25, alpha=0.65, label="Misclassified", color="#e76f51", density=True)
    axes[1].set_title("Confidence Distribution (Correct vs Errors)", fontweight="bold")
    axes[1].set_xlabel("Max Predicted Class Probability")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    axes[2].plot(abstain_df["coverage_pct"], abstain_df["accuracy"] * 100, "o-", color="#264653", label="Accuracy (%)", linewidth=2)
    axes[2].plot(abstain_df["coverage_pct"], abstain_df["macro_f1"] * 100, "s--", color="#e76f51", label="Macro F1 (%)", linewidth=2)
    axes[2].invert_xaxis()
    axes[2].set_title("Confidence-Based Selective Prediction", fontweight="bold")
    axes[2].set_xlabel("Test Coverage (%) [High -> Strict Threshold]")
    axes[2].set_ylabel("Score (%)")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "20_calibration_abstention_scer.png", dpi=200)
    plt.close(fig)

    # 4. Simulated Missingness Robustness
    print("\n[3/4] Running Simulated Missingness & Corruption Stress Tests...", flush=True)
    miss_df = run_simulated_missingness(train_raw, test_raw, y_train, y_test)
    miss_df.to_csv(V2_DIR / "simulated_missingness_robustness.csv", index=False)
    print(miss_df[["scenario", "accuracy", "macro_f1", "delta_macro_f1", "scer"]].to_string(index=False), flush=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    m_plot = miss_df.iloc[::-1]
    colors_m = ["#2a9d8f" if d == 0 else "#e76f51" if d < -0.1 else "#f4a261" for d in m_plot["macro_f1"] - miss_df.iloc[0]["macro_f1"]]
    ax.barh(m_plot["scenario"], m_plot["macro_f1"], color=colors_m, edgecolor="black", linewidth=0.5)
    for i, (f1v, dv) in enumerate(zip(m_plot["macro_f1"], m_plot["delta_macro_f1"])):
        lbl = f"{f1v:.4f}" if dv == 0 else f"{f1v:.4f} ({dv:+.4f})"
        ax.text(f1v + 0.008, i, lbl, va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Test Macro F1 (raw_text_packaging)")
    ax.set_title("Simulated Missingness & OCR Corruption Stress Test", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "19_simulated_missingness_robustness.png", dpi=200)
    plt.close(fig)

    # 5. Plot 21: Before vs After V2 Comparison
    print("\n[4/4] Generating V2 Before-vs-After Comparison Plot...", flush=True)
    bench_test = pd.read_csv(V2_DIR / "bench_test_results.csv")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    comp_rows = [
        ("Old Round-2 XGBoost (278 feats)", 0.9036, 0.9312),
        ("Old Stage-5b Stacked Ensemble", 0.9037, 0.9323),
    ] + [
        (r["model"], float(r["macro_f1"]), float(r["accuracy"]))
        for _, r in bench_test.sort_values("macro_f1", ascending=True).iterrows()
        if "ThresholdAdj" not in r["model"]
    ]
    labels = [c[0] for c in comp_rows]
    mf1s = [c[1] for c in comp_rows]
    accs = [c[2] for c in comp_rows]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos - 0.18, mf1s, height=0.36, color="#2a9d8f", label="Macro F1")
    ax.barh(y_pos + 0.18, accs, height=0.36, color="#264653", label="Accuracy")
    for i, (f, a) in enumerate(zip(mf1s, accs)):
        ax.text(max(f, a) + 0.002, i, f"MF1={f:.4f} | Acc={a:.4f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.86, 0.995)
    ax.set_title("Before vs After Optimization (70k Train / 20k Test, raw_text_packaging)", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "21_v2_hybrid_vs_baseline_comparison.png", dpi=200)
    plt.close(fig)
    print("Done! Saved all Phase 9 CSVs and plots.", flush=True)


if __name__ == "__main__":
    main()
