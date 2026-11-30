"""
Train and save the FINAL model (S6 text-informed LightGBM) for the demo app (results/demo_model/).

Identical recipe to `run_v2_200k.py --feature-mode extended_metadata --text-tags` (stage S6):
same 200k group sample (seed 2026), same validation-selected hyperparameters, and the same 5-fold out-of-fold text
probabilities (reused from that run's checkpoint). Only the full-sample text model is refitted (~3 min), because the
earlier run did not persist fitted models. The saved bundle is then verified against the recorded S6 test predictions.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from src.hybrid_pipeline import EnhancedStructuredExtractor, TextPlusTagsBuilder
from src.predict import MODEL_PATH, NovaPredictor, RAW_COLS
from src.preprocessing import _sample_by_groups

SEED = 2026
PD = Path("data/processed")
S6 = Path("results/v2_200k_extended_metadata_texttags")
FEATURE_MODE = "extended_metadata"


def main() -> None:
    t0 = time.perf_counter()
    hp = json.loads(Path("results/v2_experiments/hyperparameters_bench.json").read_text(encoding="utf-8"))
    train = _sample_by_groups(pd.read_parquet(PD / "train_full.parquet"), 200_000, seed=SEED)
    y = train["nova_group"].to_numpy(dtype=np.int64)
    ck = np.load(S6 / "ckpt_text_branch.npz")
    oof = ck["oof"]
    assert len(oof) == len(y)

    print("fitting text model (ingredients TF-IDF + category/country tags -> calibrated LinearSVC)...", flush=True)
    tb = TextPlusTagsBuilder(**hp["branch_a_text"]["builder"]).fit(train)
    clf = CalibratedClassifierCV(LinearSVC(random_state=SEED, **hp["branch_a_text"]["clf_params"]), cv=3, method="sigmoid")
    clf.fit(tb.transform(train), y)

    print("fitting structured extractor + LightGBM...", flush=True)
    ext = EnhancedStructuredExtractor(feature_mode=FEATURE_MODE, missing_strategy=hp["missing_strategy"], svd_components=48, seed=SEED)
    X_tr = np.hstack([ext.fit_transform(train), oof]).astype(np.float32)
    lgbm = LGBMClassifier(**hp["branch_b_lgbm"], random_state=SEED, n_jobs=-1, verbose=-1).fit(X_tr, y)

    cats = sorted(t[4:] for t in tb.tags.vocabulary_ if t.startswith("cat="))
    ctry = sorted(t[5:] for t in tb.tags.vocabulary_ if t.startswith("ctry="))
    meta = {"model": "S6 Text-Informed LightGBM (200k, extended_metadata + text tags)", "train_rows": int(len(y)),
            "seed": SEED, "category_vocab": cats, "country_vocab": ctry,
            "label_vocab": list(ext.top_labels_), "lang_vocab": list(ext.top_langs_)}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"text_builder": tb, "text_clf": clf, "struct_extractor": ext, "lgbm": lgbm, "meta": meta}, MODEL_PATH, compress=3)

    # Verify: run the saved bundle through the app's own code path, starting from the RAW test fields
    print("verifying saved model on test_bench via the app's inference path...", flush=True)
    test = pd.read_parquet(PD / "test_bench.parquet")
    pred = NovaPredictor().predict(test[[c for c in RAW_COLS if c in test.columns]])["pred"]
    ref = np.load(S6 / "test_predictions_and_probas.npz")["p_lgbm_test"].argmax(1) + 1
    mf1 = f1_score(test["nova_group"], pred, average="macro")
    agree = float((pred == ref).mean())
    meta.update({"test_macro_f1_app_path": round(mf1, 5), "agreement_with_recorded_predictions": round(agree, 5)})
    joblib.dump({"text_builder": tb, "text_clf": clf, "struct_extractor": ext, "lgbm": lgbm, "meta": meta}, MODEL_PATH, compress=3)
    (MODEL_PATH.parent / "demo_model_meta.json").write_text(
        json.dumps({k: v for k, v in meta.items() if not k.endswith("_vocab")}, indent=2), encoding="utf-8")
    print(f"test macro F1 via app path = {mf1:.4f} (recorded S6 LightGBM: 0.9699) | agreement with recorded predictions = {agree:.4%}")
    print(f"saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB) in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
