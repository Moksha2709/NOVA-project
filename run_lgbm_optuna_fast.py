"""
Option B: Quick 10-trial Optuna for LightGBM with tight, safe search bounds.
Run AFTER run_stage5b_fast.py completes.

NOTE: if __name__ == '__main__' guard is REQUIRED on Windows.
"""
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

from src.feature_engineering import PackagingFeatureExtractor
from src.improvements import run_cleanlab_cleaning

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROCESSED_DIR = Path("data/processed")
IMP_DIR       = Path("results/improvements")
SEED          = 2026
N_TRIALS      = 10


def main():
    IMP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"LightGBM Optuna tight-bounds ({N_TRIALS} trials)")
    print("=" * 60)

    # ── Load & extract features ────────────────────────────────────────────────
    print("\n[1/3] Loading data + features...")
    train_raw = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")
    val_raw   = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet")

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val   = val_raw["nova_group"].to_numpy(dtype=np.int64)

    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=False)
    X_train = ext.fit_transform(train_raw).astype(np.float32)
    X_val   = ext.transform(val_raw).astype(np.float32)

    # ── Cleanlab clean set ─────────────────────────────────────────────────────
    print("[2/3] Running Cleanlab...")
    t0 = time.perf_counter()
    X_clean, y_clean, _ = run_cleanlab_cleaning(X_train, y_train, seed=SEED)
    print(f"      Done in {(time.perf_counter()-t0)/60:.1f} min — {len(y_clean):,} clean samples")

    # ── Optuna objective ───────────────────────────────────────────────────────
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators":      trial.suggest_int("n_estimators",      200, 400),
            "num_leaves":        trial.suggest_categorical("num_leaves", [63, 127]),
            "learning_rate":     trial.suggest_float("learning_rate",    0.05, 0.15, log=True),
            "subsample":         trial.suggest_float("subsample",        0.70, 0.95),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.70, 0.95),
            "reg_alpha":         trial.suggest_float("reg_alpha",        1e-3, 0.5, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda",       1e-3, 1.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples",  10, 50),
        }
        model = LGBMClassifier(**params, random_state=SEED, n_jobs=1, verbose=-1)
        model.fit(X_clean, y_clean)
        preds = model.predict(X_val).astype(int)
        return f1_score(y_val, preds, labels=[1, 2, 3, 4], average="macro", zero_division=0)

    print(f"[3/3] Running Optuna ({N_TRIALS} trials)...")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED)
    )

    for t in range(N_TRIALS):
        t0 = time.perf_counter()
        study.optimize(objective, n_trials=1)
        elapsed = time.perf_counter() - t0
        print(f"  Trial {t+1:2d}/{N_TRIALS}  Val F1={study.trials[-1].value:.4f}  "
              f"Best={study.best_value:.4f}  ({elapsed:.0f}s)")

    best_params = study.best_params
    best_val_f1 = study.best_value

    print("\n" + "=" * 60)
    print(f"Best LightGBM Val Macro F1 = {best_val_f1:.4f}")
    print(f"Best params:\n{json.dumps(best_params, indent=2)}")
    print("=" * 60)

    # Compare vs hardcoded defaults
    try:
        prev = pd.read_csv(IMP_DIR / "improvements_val_metrics.csv")
        lgbm_row = prev[prev["model"].str.contains("LightGBM", na=False)]
        if not lgbm_row.empty:
            hardcoded_f1 = float(lgbm_row["macro_f1"].values[0])
            delta = best_val_f1 - hardcoded_f1
            print(f"\nHardcoded LightGBM Val F1 = {hardcoded_f1:.4f}")
            print(f"Optuna improvement:          {delta:+.4f}")
            if delta > 0.001:
                print("✅ Optuna params BETTER — update LGBM_BEST in run_stage5b_fast.py")
            else:
                print("✅ Hardcoded params good enough — no change needed")
    except FileNotFoundError:
        print("(Previous fast-track results not found)")

    out = {"best_val_macro_f1": best_val_f1, "best_params": best_params, "n_trials": N_TRIALS}
    with open(IMP_DIR / "lgbm_optuna_fast_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {IMP_DIR}/lgbm_optuna_fast_results.json")


if __name__ == "__main__":
    main()
