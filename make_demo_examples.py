"""Pick real TEST-set products (never seen in training) as one-click examples for app.py -> results/demo_model/examples.json"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import NUTRITION_100G_COLS

OUT = Path("results/demo_model/examples.json")


def _list(v) -> list[str]:
    return [str(x) for x in v] if isinstance(v, (list, np.ndarray)) else []


def main() -> None:
    te = pd.read_parquet("data/processed/test_bench.parquet")
    ok = (te["lang"] == "en") & (te["product_name"].fillna("").str.len().between(4, 60)) \
        & (te["ingredients_text"].fillna("").str.len().between(5, 400)) & (te["has_categories"] == 1) & (te["has_nutrition"] == 1)
    rng = np.random.default_rng(7)
    rows = []
    for cls in (1, 2, 3, 4):
        cand = te[ok & (te["nova_group"] == cls)]
        rows.extend(cand.iloc[rng.choice(len(cand), size=2, replace=False)].itertuples())
    # one product without an ingredient list (shows the missing-ingredients behaviour)
    no_ing = te[(te["lang"] == "en") & (te["ingredients_text"].fillna("") == "") & (te["has_categories"] == 1)
                & te["product_name"].fillna("").str.len().between(4, 60)]
    rows.append(no_ing.iloc[int(rng.integers(len(no_ing)))])

    ex = []
    for r in rows:
        r = r._asdict() if hasattr(r, "_asdict") else r.to_dict()
        ex.append({
            "product_name": str(r["product_name"]), "ingredients_text": "" if pd.isna(r["ingredients_text"]) else str(r["ingredients_text"]),
            "categories_tags": _list(r["categories_tags"]), "countries_tags": _list(r["countries_tags"]),
            "additives_tags": _list(r["additives_tags"]), "lang": str(r["lang"]), "true_nova": int(r["nova_group"]),
            "brands": "" if pd.isna(r["brands"]) else str(r["brands"]), "labels_tags": _list(r["labels_tags"]),
            "nutrition": {c: (None if pd.isna(r[c]) else round(float(r[c]), 3)) for c in NUTRITION_100G_COLS},
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding="utf-8")
    for e in ex:
        print(e["true_nova"], "|", e["product_name"], "|", e["ingredients_text"][:70])


if __name__ == "__main__":
    main()
