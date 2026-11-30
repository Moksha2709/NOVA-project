"""
MLP + LightGBM (and MLP + LightGBM + XGBoost) Experiment on raw_text_packaging.

Follows strict no-leakage discipline:
  - Feature extractor and StandardScaler fit ONLY on training split
  - Cleanlab noise filtering on training split only
  - MLP early stopping and blend weights selected ONLY on validation Macro F1
  - Test split evaluated ONCE at the end
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe
from src.feature_engineering import PackagingFeatureExtractor
from src.improvements import run_cleanlab_cleaning

PROCESSED_DIR = Path("data/processed")
IMP_DIR = Path("results/improvements")
SEED = 2026

XGB_BEST = {
    "n_estimators": 403,
    "max_depth": 9,
    "learning_rate": 0.11540061424164137,
    "subsample": 0.7991364646447663,
    "colsample_bytree": 0.8730865776312007,
    "reg_alpha": 0.01678313038219111,
    "reg_lambda": 0.34304709687412294,
    "min_child_weight": 7,
    "gamma": 0.3193138502288908,
}

LGBM_BEST = {
    "n_estimators": 350,
    "num_leaves": 127,
    "learning_rate": 0.09,
    "subsample": 0.85,
    "colsample_bytree": 0.90,
    "reg_alpha": 0.05,
    "reg_lambda": 0.50,
    "min_child_samples": 20,
}


class ResBlock(nn.Module):
    """Residual MLP block with LayerNorm, SiLU, and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularMLP(nn.Module):
    """Regularized Residual MLP for tabular + TF-IDF NOVA classification."""

    def __init__(self, in_dim: int, hidden_dim: int = 384, n_classes: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResBlock(hidden_dim, dropout=dropout)
        self.res2 = ResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = SEED,
    max_epochs: int = 35,
    patience: int = 7,
    batch_size: int = 512,
) -> tuple[TabularMLP, StandardScaler, float]:
    """Train PyTorch TabularMLP with early stopping on validation Macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr), -10.0, 10.0).astype(np.float32)
    X_va_sc = np.clip(scaler.transform(X_va), -10.0, 10.0).astype(np.float32)

    tr_ds = TensorDataset(torch.from_numpy(X_tr_sc), torch.from_numpy(y_tr - 1))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TabularMLP(in_dim=X_tr_sc.shape[1], hidden_dim=384, n_classes=4, dropout=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    X_va_t = torch.from_numpy(X_va_sc)

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_preds = va_logits.argmax(dim=1).numpy() + 1
        va_f1 = f1_score(y_va, va_preds, labels=NOVA_CLASSES, average="macro", zero_division=0)

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1 or no_improve == 0:
            print(
                f"    Epoch {epoch:2d}/{max_epochs}  loss={total_loss/len(X_tr_sc):.4f}  "
                f"Val MF1={va_f1:.4f}  Best={best_f1:.4f}",
                flush=True,
            )

        if no_improve >= patience:
            print(f"    Early stopping at epoch {epoch} (best Val MF1={best_f1:.4f})", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, best_f1


@torch.no_grad()
def predict_mlp_proba(model: TabularMLP, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    X_sc = np.clip(scaler.transform(X), -10.0, 10.0).astype(np.float32)
    logits = model(torch.from_numpy(X_sc))
    return torch.softmax(logits, dim=1).numpy()


def main() -> None:
    IMP_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("MLP + LightGBM (+ XGBoost) EXPERIMENT on raw_text_packaging")
    print("=" * 65)

    # 1. Load data
    print("\n[1/5] Loading train/val/test parquets...")
    train_raw = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")
    val_raw = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet")
    test_raw = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet")

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_raw["nova_group"].to_numpy(dtype=np.int64)

    # 2. Extract features
    print("[2/5] Extracting raw_text_packaging features...")
    ext = PackagingFeatureExtractor(feature_mode="raw_text_packaging", as_dataframe=False)
    X_train = ext.fit_transform(train_raw).astype(np.float32)
    X_val = ext.transform(val_raw).astype(np.float32)
    X_test = ext.transform(test_raw).astype(np.float32)

    # 3. Cleanlab
    print("[3/5] Running Cleanlab cleaning on train set...")
    X_clean, y_clean, _ = run_cleanlab_cleaning(X_train, y_train, seed=SEED)

    # 4. Train base models
    print("\n[4/5] Training PyTorch MLP, LightGBM, and XGBoost...")

    print("  -> Training PyTorch Residual MLP...")
    t0 = time.perf_counter()
    mlp, scaler, _ = train_mlp(X_clean, y_clean, X_val, y_val, seed=SEED)
    mlp_time = time.perf_counter() - t0
    mlp_val_pr = predict_mlp_proba(mlp, scaler, X_val)
    mlp_test_pr = predict_mlp_proba(mlp, scaler, X_test)
    mlp_val_p = mlp_val_pr.argmax(axis=1) + 1
    mlp_test_p = mlp_test_pr.argmax(axis=1) + 1

    rv_mlp = evaluate_predictions("PyTorch MLP (Cleanlab)", y_val, mlp_val_p, mlp_val_pr, mlp_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_mlp = evaluate_predictions("PyTorch MLP (Cleanlab)", y_test, mlp_test_p, mlp_test_pr, mlp_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    print(f"     MLP       -> Val MF1={rv_mlp['macro_f1']:.4f} | Test MF1={rt_mlp['macro_f1']:.4f} | Test Acc={rt_mlp['accuracy']:.4f}")

    print("  -> Training LightGBM...")
    t0 = time.perf_counter()
    lgbm = LGBMClassifier(**LGBM_BEST, random_state=SEED, n_jobs=1, verbose=-1)
    lgbm.fit(X_clean, y_clean)
    lgbm_time = time.perf_counter() - t0
    lgbm_val_pr = lgbm.predict_proba(X_val)
    lgbm_test_pr = lgbm.predict_proba(X_test)
    lgbm_val_p = lgbm_val_pr.argmax(axis=1) + 1
    lgbm_test_p = lgbm_test_pr.argmax(axis=1) + 1

    rv_lgbm = evaluate_predictions("LightGBM (Cleanlab)", y_val, lgbm_val_p, lgbm_val_pr, lgbm_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_lgbm = evaluate_predictions("LightGBM (Cleanlab)", y_test, lgbm_test_p, lgbm_test_pr, lgbm_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    print(f"     LightGBM  -> Val MF1={rv_lgbm['macro_f1']:.4f} | Test MF1={rt_lgbm['macro_f1']:.4f} | Test Acc={rt_lgbm['accuracy']:.4f}")

    print("  -> Training XGBoost (Optuna-best)...")
    t0 = time.perf_counter()
    xgb = XGBClassifier(**XGB_BEST, tree_method="hist", eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0)
    xgb.fit(X_clean, y_clean - 1)
    xgb_time = time.perf_counter() - t0
    xgb_val_pr = xgb.predict_proba(X_val)
    xgb_test_pr = xgb.predict_proba(X_test)
    xgb_val_p = xgb_val_pr.argmax(axis=1) + 1
    xgb_test_p = xgb_test_pr.argmax(axis=1) + 1

    rv_xgb = evaluate_predictions("XGBoost (Optuna+Cleanlab)", y_val, xgb_val_p, xgb_val_pr, xgb_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_xgb = evaluate_predictions("XGBoost (Optuna+Cleanlab)", y_test, xgb_test_p, xgb_test_pr, xgb_time, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    print(f"     XGBoost   -> Val MF1={rv_xgb['macro_f1']:.4f} | Test MF1={rt_xgb['macro_f1']:.4f} | Test Acc={rt_xgb['accuracy']:.4f}")

    # 5. Blend MLP + LightGBM (selected strictly on Validation Macro F1)
    print("\n[5/5] Tuning blend weights on Validation Macro F1...")
    best_w, best_vf1 = 0.0, -1.0
    for w in np.linspace(0.0, 1.0, 41):
        blend_va = w * mlp_val_pr + (1.0 - w) * lgbm_val_pr
        vf1 = f1_score(y_val, blend_va.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0)
        if vf1 > best_vf1:
            best_w, best_vf1 = float(w), float(vf1)
    print(f"  Best MLP+LightGBM weight: w_mlp={best_w:.3f}, w_lgbm={1-best_w:.3f} (Val MF1={best_vf1:.4f})")

    ml_val_pr = best_w * mlp_val_pr + (1.0 - best_w) * lgbm_val_pr
    ml_test_pr = best_w * mlp_test_pr + (1.0 - best_w) * lgbm_test_pr
    rv_ml = evaluate_predictions("MLP + LightGBM", y_val, ml_val_pr.argmax(axis=1) + 1, ml_val_pr, 0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_ml = evaluate_predictions("MLP + LightGBM", y_test, ml_test_pr.argmax(axis=1) + 1, ml_test_pr, 0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")

    # 3-way blend: MLP + LightGBM + XGBoost
    best_w3, best_vf1_3 = (0.2, 0.4, 0.4), -1.0
    grid = np.linspace(0.0, 1.0, 21)
    for w_m in grid:
        for w_l in grid:
            if w_m + w_l > 1.0 + 1e-9:
                continue
            w_x = max(0.0, 1.0 - w_m - w_l)
            b_va = w_m * mlp_val_pr + w_l * lgbm_val_pr + w_x * xgb_val_pr
            vf1 = f1_score(y_val, b_va.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0)
            if vf1 > best_vf1_3:
                best_w3 = (float(w_m), float(w_l), float(w_x))
                best_vf1_3 = float(vf1)
    print(f"  Best 3-way weights: MLP={best_w3[0]:.2f}, LGBM={best_w3[1]:.2f}, XGB={best_w3[2]:.2f} (Val MF1={best_vf1_3:.4f})")

    tri_val_pr = best_w3[0] * mlp_val_pr + best_w3[1] * lgbm_val_pr + best_w3[2] * xgb_val_pr
    tri_test_pr = best_w3[0] * mlp_test_pr + best_w3[1] * lgbm_test_pr + best_w3[2] * xgb_test_pr
    rv_tri = evaluate_predictions("MLP + LightGBM + XGBoost", y_val, tri_val_pr.argmax(axis=1) + 1, tri_val_pr, 0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging_val")
    rt_tri = evaluate_predictions("MLP + LightGBM + XGBoost", y_test, tri_test_pr.argmax(axis=1) + 1, tri_test_pr, 0.0, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")

    # Save results
    val_df = results_to_dataframe([rv_mlp, rv_lgbm, rv_xgb, rv_ml, rv_tri])
    test_df = results_to_dataframe([rt_mlp, rt_lgbm, rt_xgb, rt_ml, rt_tri])
    val_df.to_csv(IMP_DIR / "mlp_lgbm_val_metrics.csv", index=False)
    test_df.to_csv(IMP_DIR / "mlp_lgbm_test_metrics.csv", index=False)

    with open(IMP_DIR / "mlp_lgbm_weights.json", "w") as f:
        json.dump(
            {
                "mlp_lgbm": {"w_mlp": best_w, "w_lgbm": 1.0 - best_w, "val_macro_f1": best_vf1},
                "mlp_lgbm_xgb": {"w_mlp": best_w3[0], "w_lgbm": best_w3[1], "w_xgb": best_w3[2], "val_macro_f1": best_vf1_3},
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 72)
    print("TEST RESULTS COMPARISON (Previous Best Stacked Ensemble = 0.9037 MF1 / 0.9323 Acc)")
    print("=" * 72)
    for r in [rt_mlp, rt_lgbm, rt_xgb, rt_ml, rt_tri]:
        print(
            f"  {r['model']:28s} | Acc={r['accuracy']:.4f} | "
            f"MF1={r['macro_f1']:.4f} ({r['macro_f1'] - 0.9037:+.4f}) | "
            f"ROC-AUC={r['roc_auc_ovr_macro']:.4f}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
