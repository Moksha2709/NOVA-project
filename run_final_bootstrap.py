"""
Paired group-block bootstrap (B=1000) on test_bench for the validation-selected model of each stage.
Resamples split_group_id blocks (near-duplicates move together), so CIs are not over-optimistic.

Output: results/final_bootstrap_ci.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
B = 1000
SEED = 2026


def macro_f1(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Weighted (bootstrap-count) macro F1 for labels 1..4."""
    f1s = []
    for c in (1, 2, 3, 4):
        tp = np.sum(w * ((p == c) & (y == c)))
        fp = np.sum(w * ((p == c) & (y != c)))
        fn = np.sum(w * ((p != c) & (y == c)))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def main() -> None:
    s2 = np.load(R / "v2_experiments/test_predictions_and_probas.npz")
    y = s2["y_test"].astype(int)
    groups = s2["test_groups"]
    # test_bench row order is identical in every script (read straight from test_bench.parquet)
    y_check = pd.read_parquet("data/processed/test_bench.parquet", columns=["nova_group"])["nova_group"].to_numpy()
    assert np.array_equal(y, y_check)

    def load(path: str, key: str) -> np.ndarray:
        z = np.load(R / path)
        assert np.array_equal(z["y_test"].astype(int), y)
        return z[key].argmax(axis=1) + 1

    models = {
        "S2 70k packaging-only: Text-Informed LightGBM": s2["p_lgbm_inf_test"].argmax(axis=1) + 1,
        "S3 200k packaging-only: Text-Informed LightGBM": load("v2_200k/test_predictions_and_probas.npz", "p_lgbm_test"),
        "S4 200k +category: Text-Informed LightGBM": load("v2_200k_packaging_plus_category/test_predictions_and_probas.npz", "p_lgbm_test"),
        "S5 200k +category+tag-text: 5-Model Blend": load("v2_200k_packaging_plus_category_texttags/test_predictions_and_probas.npz", "p_blend_test"),
        "S5 200k +category+tag-text: Text-Informed LightGBM": load("v2_200k_packaging_plus_category_texttags/test_predictions_and_probas.npz", "p_lgbm_test"),
        "S6 200k +name/brand/labels/lang: Text-Informed LightGBM (FINAL)": load("v2_200k_extended_metadata_texttags/test_predictions_and_probas.npz", "p_lgbm_test"),
    }
    names = list(models)
    preds = np.stack([models[n] for n in names])

    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    boot = np.zeros((B, len(names)))
    for b in range(B):
        g_counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = g_counts[inv].astype(float)
        boot[b] = [macro_f1(y, preds[i], w) for i in range(len(names))]

    point = np.array([macro_f1(y, preds[i], np.ones_like(y, dtype=float)) for i in range(len(names))])
    rows = []
    for i, n in enumerate(names):
        row = {"model": n, "test_macro_f1": point[i],
               "ci95_low": np.percentile(boot[:, i], 2.5), "ci95_high": np.percentile(boot[:, i], 97.5)}
        ref = names.index("S5 200k +category+tag-text: 5-Model Blend") if n.startswith("S6") else i - 1
        if i > 0:  # paired delta vs the previous stage's selected model
            d = boot[:, i] - boot[:, ref]
            row.update({"compared_to": names[ref], "delta": point[i] - point[ref],
                        "delta_ci95_low": np.percentile(d, 2.5), "delta_ci95_high": np.percentile(d, 97.5),
                        "p_value_one_sided": float(np.mean(d <= 0))})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(R / "final_bootstrap_ci.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
