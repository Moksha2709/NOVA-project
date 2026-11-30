"""
Subgroup robustness of the FINAL models (from saved test predictions; no retraining).

Compares the packaging-only headline (S3 Text-Informed LightGBM) and the final model (S6 Text-Informed LightGBM)
across language, country, ingredient-text presence and brand novelty (brand absent from the 200k train sample).
Output: results/final_robustness_subgroups.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.preprocessing import _sample_by_groups

R = Path("results")
PD = Path("data/processed")


def main() -> None:
    te = pd.read_parquet(PD / "test_bench.parquet", columns=["nova_group", "lang", "countries_tags", "ingredients_text", "brands"])
    y = te["nova_group"].to_numpy()
    s3 = np.load(R / "v2_200k/test_predictions_and_probas.npz")
    s6 = np.load(R / "v2_200k_extended_metadata_texttags/test_predictions_and_probas.npz")
    assert np.array_equal(s3["y_test"], y) and np.array_equal(s6["y_test"], y)
    preds = {"packaging_only_S3": s3["p_lgbm_test"].argmax(1) + 1, "final_S6": s6["p_lgbm_test"].argmax(1) + 1}

    tr = _sample_by_groups(pd.read_parquet(PD / "train_full.parquet", columns=["split_group_id", "nova_group", "brands"]), 200_000, seed=2026)
    train_brands = set(tr["brands"].fillna("").str.strip().str.lower()) - {""}
    brand = te["brands"].fillna("").str.strip().str.lower()

    def has_country(tag: str) -> np.ndarray:
        return np.array([isinstance(c, (list, np.ndarray)) and tag in list(c) for c in te["countries_tags"]])

    groups: list[tuple[str, str, np.ndarray]] = []
    for lg in ["en", "fr", "de", "es", "it"]:
        groups.append(("Language", lg, (te["lang"] == lg).to_numpy()))
    groups.append(("Language", "other", (~te["lang"].isin(["en", "fr", "de", "es", "it"])).to_numpy()))
    for c in ["en:united-states", "en:france", "en:germany", "en:spain", "en:united-kingdom"]:
        groups.append(("Country", c.split(":")[1], has_country(c)))
    has_ing = te["ingredients_text"].fillna("").str.strip().str.len().to_numpy() > 0
    groups += [("Ingredients text", "present", has_ing), ("Ingredients text", "missing", ~has_ing)]
    groups += [("Brand", "seen in train", (brand.isin(train_brands) & (brand != "")).to_numpy()),
               ("Brand", "unseen in train", (~brand.isin(train_brands) & (brand != "")).to_numpy()),
               ("Brand", "no brand", (brand == "").to_numpy())]

    rows = []
    for dim, name, m in groups:
        row = {"dimension": dim, "subgroup": name, "n": int(m.sum())}
        for k, p in preds.items():
            row[f"{k}_accuracy"] = accuracy_score(y[m], p[m])
            # macro F1 over the classes that occur in the subgroup (e.g. NOVA 3/4 never occur without ingredients;
            # averaging over absent classes would add artificial zeros)
            row[f"{k}_macro_f1"] = f1_score(y[m], p[m], labels=np.unique(y[m]), average="macro", zero_division=0)
        row["classes_present"] = ",".join(map(str, np.unique(y[m])))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(R / "final_robustness_subgroups.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
