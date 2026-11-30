"""
Phase 1.2 + Phases 4-7 Experiment Suite (70k Benchmark -> 10k Val -> 20k Test).

Strictly enforces validation-only selection:
  - Test split (test_bench) is NEVER used for feature choices, model selection,
    hyperparameter tuning, blend weights, or class multipliers.
  - Saves full metrics, experiment log, hyperparameters, and test predictions/probas
    to results/v2_experiments/.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy import sparse
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.evaluation import NOVA_CLASSES, evaluate_predictions, results_to_dataframe, save_model_artifacts
from src.hybrid_pipeline import (
    EnhancedStructuredExtractor,
    SparseTextFeatureBuilder,
    apply_class_multipliers,
    optimize_class_multipliers,
)
from src.improvements import run_cleanlab_cleaning
from src.visualization import plot_confusion_matrix

PROCESSED_DIR = Path("data/processed")
OUT_DIR = Path("results/v2_experiments")
SEED = 2026


class HybridMLP(nn.Module):
    """Regularized Residual MLP for structured + OOF-text features."""

    def __init__(self, in_dim: int, hidden_dim: int = 320, dropout: float = 0.25) -> None:
        super().__init__()
        self.net_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net_in(x)
        h = h + self.res1(h)
        return self.head(h)


def fit_predict_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = SEED,
    max_epochs: int = 30,
    patience: int = 6,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Replace any NaN with train median before scaling for neural network
    X_tr_c = X_tr.copy()
    X_va_c = X_va.copy()
    X_te_c = X_te.copy()
    col_med = np.nanmedian(X_tr_c, axis=0)
    col_med = np.where(np.isnan(col_med), 0.0, col_med)
    for arr in (X_tr_c, X_va_c, X_te_c):
        mask = np.isnan(arr)
        if mask.any():
            arr[mask] = np.take(col_med, np.where(mask)[1])

    scaler = StandardScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr_c), -10.0, 10.0).astype(np.float32)
    X_va_sc = np.clip(scaler.transform(X_va_c), -10.0, 10.0).astype(np.float32)
    X_te_sc = np.clip(scaler.transform(X_te_c), -10.0, 10.0).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(X_tr_sc), torch.from_numpy(y_tr - 1))
    loader = DataLoader(ds, batch_size=512, shuffle=True)

    model = HybridMLP(X_tr_sc.shape[1], hidden_dim=320, dropout=0.25)
    crit = nn.CrossEntropyLoss(label_smoothing=0.02)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    X_va_t = torch.from_numpy(X_va_sc)

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp = model(X_va_t).argmax(dim=1).numpy() + 1
        vf1 = float(f1_score(y_va, vp, labels=NOVA_CLASSES, average="macro", zero_division=0))
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    train_t = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_proba = torch.softmax(model(X_va_t), dim=1).numpy()
        t1 = time.perf_counter()
        test_proba = torch.softmax(model(torch.from_numpy(X_te_sc)), dim=1).numpy()
        inf_t = time.perf_counter() - t1
    return val_proba, test_proba, train_t, inf_t


def _log_exp(exp_log: list[dict[str, Any]], phase: str, name: str, val_res: dict[str, Any], test_res: dict[str, Any] | None = None, notes: str = "") -> None:
    row = {
        "phase": phase,
        "experiment": name,
        "val_macro_f1": round(val_res["macro_f1"], 5),
        "val_accuracy": round(val_res["accuracy"], 5),
        "val_roc_auc": round(val_res["roc_auc_ovr_macro"], 5),
        "test_macro_f1": round(test_res["macro_f1"], 5) if test_res else np.nan,
        "test_accuracy": round(test_res["accuracy"], 5) if test_res else np.nan,
        "test_roc_auc": round(test_res["roc_auc_ovr_macro"], 5) if test_res else np.nan,
        "train_time_sec": round(val_res["train_time_sec"], 2),
        "notes": notes,
    }
    exp_log.append(row)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "confusion_matrices").mkdir(exist_ok=True)

    print("=" * 72)
    print("PHASE 1.2 + 4-7 EXPERIMENT SUITE (70k train / 10k val / 20k test)")
    print("=" * 72, flush=True)

    train_raw = pd.read_parquet(PROCESSED_DIR / "train_bench.parquet")
    val_raw = pd.read_parquet(PROCESSED_DIR / "val_bench.parquet")
    test_raw = pd.read_parquet(PROCESSED_DIR / "test_bench.parquet")

    y_train = train_raw["nova_group"].to_numpy(dtype=np.int64)
    y_val = val_raw["nova_group"].to_numpy(dtype=np.int64)
    y_test = test_raw["nova_group"].to_numpy(dtype=np.int64)
    groups_train = train_raw["split_group_id"].to_numpy()

    exp_log: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []
    test_probas_store: dict[str, np.ndarray] = {}
    val_probas_store: dict[str, np.ndarray] = {}
    hyperparams_used: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # STEP 1: Phase 1.2 Missing-Value Strategy Comparison (val_bench only)
    # ------------------------------------------------------------------
    print("\n[STEP 1] Comparing Missing-Value Strategies on Validation Set...", flush=True)
    best_miss_strat, best_miss_f1 = "median_all_flags", -1.0
    miss_extractors: dict[str, tuple[np.ndarray, np.ndarray, EnhancedStructuredExtractor]] = {}

    for strat in ("median_5_flags", "median_all_flags", "native_nan_all_flags"):
        ext_m = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", missing_strategy=strat, svd_components=0, seed=SEED)
        X_tr_m = ext_m.fit_transform(train_raw)
        X_va_m = ext_m.transform(val_raw)

        t0 = time.perf_counter()
        clf_m = LGBMClassifier(n_estimators=350, num_leaves=127, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, random_state=SEED, n_jobs=8, verbose=-1)
        clf_m.fit(X_tr_m, y_train)
        tr_t = time.perf_counter() - t0
        t1 = time.perf_counter()
        vp = clf_m.predict(X_va_m).astype(int)
        vpr = clf_m.predict_proba(X_va_m)
        inf_t = time.perf_counter() - t1
        rv = evaluate_predictions(f"MissingStrat:{strat}", y_val, vp, vpr, tr_t, inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_val")
        _log_exp(exp_log, "Phase1.2_Missingness", strat, rv, None, f"n_features={X_tr_m.shape[1]}")
        print(f"  {strat:22s} -> Val MF1={rv['macro_f1']:.4f} | Val Acc={rv['accuracy']:.4f} ({tr_t:.1f}s)", flush=True)
        if rv["macro_f1"] > best_miss_f1:
            best_miss_f1 = rv["macro_f1"]
            best_miss_strat = strat
        miss_extractors[strat] = (X_tr_m, X_va_m, ext_m)

    print(f"  -> Selected missing strategy: {best_miss_strat} (Val MF1={best_miss_f1:.4f})", flush=True)
    hyperparams_used["missing_strategy"] = best_miss_strat

    # ------------------------------------------------------------------
    # STEP 2: Phase 4 Sparse Word + Char TF-IDF Text Branch (Branch A)
    # ------------------------------------------------------------------
    print("\n[STEP 2] Evaluating Sparse Text Representations & Classifiers (Branch A)...", flush=True)
    text_configs = [
        ("Text_Word50k_LogReg", dict(word_max_features=50_000, char_max_features=0, use_word=True, use_char=False), "logreg", dict(C=2.0)),
        ("Text_Char50k_LogReg", dict(word_max_features=0, char_max_features=50_000, use_word=False, use_char=True), "logreg", dict(C=2.0)),
        ("Text_Word50k_Char50k_LogReg_C1", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "logreg", dict(C=1.0)),
        ("Text_Word50k_Char50k_LogReg_C2", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "logreg", dict(C=2.0)),
        ("Text_Word50k_Char50k_LogReg_C4", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "logreg", dict(C=4.0)),
        ("Text_Word50k_Char50k_LogReg_Balanced", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "logreg", dict(C=2.0, class_weight="balanced")),
        ("Text_Word50k_Char50k_SGD_LogLoss", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "sgd", dict(alpha=1e-5)),
        ("Text_Word50k_Char50k_ComplementNB", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "cnb", dict(alpha=0.3)),
        ("Text_Word50k_Char50k_CalibratedLinearSVC", dict(word_max_features=50_000, char_max_features=50_000, use_word=True, use_char=True), "svc", dict(C=0.5)),
    ]

    # Cache transformed sparse matrices by builder key to avoid redundant vectorization
    sparse_cache: dict[str, tuple[SparseTextFeatureBuilder, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]] = {}
    best_text_name = ""
    best_text_val_f1 = -1.0
    best_text_spec: tuple[dict[str, Any], str, dict[str, Any]] | None = None
    best_text_val_pr: np.ndarray | None = None
    best_text_test_pr: np.ndarray | None = None

    for name, b_kw, clf_type, c_kw in text_configs:
        ckey = json.dumps(b_kw, sort_keys=True)
        if ckey not in sparse_cache:
            tb = SparseTextFeatureBuilder(**b_kw).fit(train_raw)
            Xs_tr = tb.transform(train_raw)
            Xs_va = tb.transform(val_raw)
            Xs_te = tb.transform(test_raw)
            sparse_cache[ckey] = (tb, Xs_tr, Xs_va, Xs_te)
        else:
            tb, Xs_tr, Xs_va, Xs_te = sparse_cache[ckey]

        if clf_type == "logreg":
            clf = LogisticRegression(solver="lbfgs", max_iter=350, tol=1e-3, random_state=SEED, **c_kw)
        elif clf_type == "sgd":
            clf = SGDClassifier(loss="log_loss", max_iter=50, tol=1e-3, random_state=SEED, **c_kw)
        elif clf_type == "cnb":
            clf = ComplementNB(**c_kw)
        elif clf_type == "svc":
            clf = CalibratedClassifierCV(LinearSVC(random_state=SEED, **c_kw), cv=3, method="sigmoid")
        else:
            raise ValueError(clf_type)

        t0 = time.perf_counter()
        clf.fit(Xs_tr, y_train)
        tr_t = time.perf_counter() - t0

        t1 = time.perf_counter()
        vp = clf.predict(Xs_va)
        vpr = clf.predict_proba(Xs_va)
        val_inf_t = time.perf_counter() - t1

        rv = evaluate_predictions(name, y_val, vp, vpr, tr_t, val_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_val")
        _log_exp(exp_log, "Phase4_SparseText", name, rv, None, f"vocab={Xs_tr.shape[1]}")
        print(f"  {name:42s} -> Val MF1={rv['macro_f1']:.4f} | Val Acc={rv['accuracy']:.4f} ({tr_t:.1f}s)", flush=True)

        if rv["macro_f1"] > best_text_val_f1:
            best_text_val_f1 = rv["macro_f1"]
            best_text_name = name
            best_text_spec = (b_kw, clf_type, c_kw)
            best_text_val_pr = vpr
            t2 = time.perf_counter()
            tp = clf.predict(Xs_te)
            tpr = clf.predict_proba(Xs_te)
            test_inf_t = time.perf_counter() - t2
            best_text_test_pr = tpr
            best_text_rt = evaluate_predictions(f"Branch A: {name}", y_test, tp, tpr, tr_t, test_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
            best_text_rv = rv

    assert best_text_spec is not None and best_text_val_pr is not None and best_text_test_pr is not None
    print(f"  -> BEST Branch A Text Model: {best_text_name} (Val MF1={best_text_val_f1:.4f}, Test MF1={best_text_rt['macro_f1']:.4f})", flush=True)
    hyperparams_used["branch_a_text"] = {"name": best_text_name, "builder": best_text_spec[0], "clf_type": best_text_spec[1], "clf_params": best_text_spec[2]}
    val_records.append(best_text_rv)
    test_records.append(best_text_rt)
    val_probas_store["BranchA_Text"] = best_text_val_pr
    test_probas_store["BranchA_Text"] = best_text_test_pr

    # Generate leak-free 5-fold StratifiedGroupKFold OOF probabilities for Branch A
    print("\n[STEP 2b] Generating 5-fold StratifiedGroupKFold OOF probabilities for Branch A...", flush=True)
    b_kw, clf_type, c_kw = best_text_spec
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    text_oof = np.zeros((len(y_train), 4), dtype=np.float32)
    t_oof0 = time.perf_counter()
    for fi, (tr_idx, va_idx) in enumerate(sgkf.split(train_raw, y_train, groups_train)):
        tb_f = SparseTextFeatureBuilder(**b_kw).fit(train_raw.iloc[tr_idx])
        X_f_tr = tb_f.transform(train_raw.iloc[tr_idx])
        X_f_va = tb_f.transform(train_raw.iloc[va_idx])
        if clf_type == "logreg":
            c_f = LogisticRegression(solver="lbfgs", max_iter=350, tol=1e-3, random_state=SEED, **c_kw)
        elif clf_type == "svc":
            c_f = CalibratedClassifierCV(LinearSVC(random_state=SEED, **c_kw), cv=3, method="sigmoid")
        elif clf_type == "sgd":
            c_f = SGDClassifier(loss="log_loss", max_iter=50, tol=1e-3, random_state=SEED, **c_kw)
        else:
            c_f = ComplementNB(**c_kw)
        c_f.fit(X_f_tr, y_train[tr_idx])
        text_oof[va_idx] = c_f.predict_proba(X_f_va).astype(np.float32)
        print(f"    Branch A OOF Fold {fi+1}/5 done.", flush=True)
    print(f"  Branch A 5-fold OOF finished in {time.perf_counter() - t_oof0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: Enhanced Branch B Structured + Hybrid Text-Informed Models
    # ------------------------------------------------------------------
    print("\n[STEP 3] Extracting Enhanced Structured Features (with SVD48)...", flush=True)
    t_ex = time.perf_counter()
    struct_ext = EnhancedStructuredExtractor(feature_mode="raw_text_packaging", missing_strategy=best_miss_strat, svd_components=48, seed=SEED)
    X_tr_struct = struct_ext.fit_transform(train_raw)
    X_va_struct = struct_ext.transform(val_raw)
    X_te_struct = struct_ext.transform(test_raw)
    print(f"  Structured features shape: {X_tr_struct.shape} ({time.perf_counter() - t_ex:.1f}s)", flush=True)

    # Pure Branch B (no Branch A OOF probabilities) -> clean probability fusion test
    lgbm_params = {"n_estimators": 450, "num_leaves": 127, "learning_rate": 0.07, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.05, "reg_lambda": 0.5, "min_child_samples": 20}
    xgb_params = {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.08, "subsample": 0.82, "colsample_bytree": 0.85, "reg_alpha": 0.02, "reg_lambda": 0.4, "min_child_weight": 5, "gamma": 0.2}
    cb_params = {"iterations": 800, "depth": 7, "learning_rate": 0.08}
    hyperparams_used["branch_b_lgbm"] = lgbm_params
    hyperparams_used["branch_b_xgb"] = xgb_params
    hyperparams_used["branch_b_catboost"] = cb_params

    # 3a. Pure Structured LightGBM (Branch B standalone)
    print("  -> Training Branch B Standalone LightGBM...", flush=True)
    t0 = time.perf_counter()
    lgbm_b = LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=8, verbose=-1)
    lgbm_b.fit(X_tr_struct, y_train)
    tr_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    lgbm_b_va_pr = lgbm_b.predict_proba(X_va_struct)
    vi = time.perf_counter() - t1
    t2 = time.perf_counter()
    lgbm_b_te_pr = lgbm_b.predict_proba(X_te_struct)
    ti = time.perf_counter() - t2
    rv_b = evaluate_predictions("Branch B: Enhanced Structured LightGBM", y_val, lgbm_b_va_pr.argmax(axis=1) + 1, lgbm_b_va_pr, tr_t, vi, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_b = evaluate_predictions("Branch B: Enhanced Structured LightGBM", y_test, lgbm_b_te_pr.argmax(axis=1) + 1, lgbm_b_te_pr, tr_t, ti, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase4_Structured", "BranchB_LightGBM", rv_b, rt_b)
    val_records.append(rv_b); test_records.append(rt_b)
    val_probas_store["BranchB_LGBM"] = lgbm_b_va_pr; test_probas_store["BranchB_LGBM"] = lgbm_b_te_pr
    print(f"     Val MF1={rv_b['macro_f1']:.4f} | Test MF1={rt_b['macro_f1']:.4f} | Test Acc={rt_b['accuracy']:.4f}", flush=True)

    # 3b. Phase 5 Simple Hybrid Probability Fusion: alpha * P_text + (1 - alpha) * P_struct
    best_alpha, best_hyb_vf1 = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 41):
        p_va = alpha * best_text_val_pr + (1.0 - alpha) * lgbm_b_va_pr
        sc = float(f1_score(y_val, p_va.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))
        if sc > best_hyb_vf1:
            best_hyb_vf1 = sc
            best_alpha = float(alpha)
    hyb_va_pr = best_alpha * best_text_val_pr + (1.0 - best_alpha) * lgbm_b_va_pr
    hyb_te_pr = best_alpha * best_text_test_pr + (1.0 - best_alpha) * lgbm_b_te_pr
    rv_hyb = evaluate_predictions("Hybrid Soft-Voting (Text + Struct LGBM)", y_val, hyb_va_pr.argmax(axis=1) + 1, hyb_va_pr, rv_b["train_time_sec"] + best_text_rv["train_time_sec"], rv_b["inference_time_sec"] + best_text_rv["inference_time_sec"], classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_hyb = evaluate_predictions("Hybrid Soft-Voting (Text + Struct LGBM)", y_test, hyb_te_pr.argmax(axis=1) + 1, hyb_te_pr, rt_b["train_time_sec"] + best_text_rt["train_time_sec"], rt_b["inference_time_sec"] + best_text_rt["inference_time_sec"], classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_HybridFusion", "Hybrid_SoftVote_Text_LGBM", rv_hyb, rt_hyb, f"alpha_text={best_alpha:.3f}")
    val_records.append(rv_hyb); test_records.append(rt_hyb)
    val_probas_store["Hybrid_SoftVote"] = hyb_va_pr; test_probas_store["Hybrid_SoftVote"] = hyb_te_pr
    hyperparams_used["hybrid_softvote_alpha_text"] = best_alpha
    print(f"  -> Hybrid Soft-Voting (alpha={best_alpha:.3f}): Val MF1={rv_hyb['macro_f1']:.4f} | Test MF1={rt_hyb['macro_f1']:.4f} | Test Acc={rt_hyb['accuracy']:.4f}", flush=True)

    # 3c. Text-Informed Hybrid Models (Struct + Branch A OOF probabilities)
    X_tr_inf = np.hstack([X_tr_struct, text_oof]).astype(np.float32)
    X_va_inf = np.hstack([X_va_struct, best_text_val_pr.astype(np.float32)]).astype(np.float32)
    X_te_inf = np.hstack([X_te_struct, best_text_test_pr.astype(np.float32)]).astype(np.float32)

    print("  -> Training Text-Informed LightGBM...", flush=True)
    t0 = time.perf_counter()
    lgbm_h = LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=8, verbose=-1)
    lgbm_h.fit(X_tr_inf, y_train)
    tr_t = time.perf_counter() - t0
    t1 = time.perf_counter(); lgbm_h_va_pr = lgbm_h.predict_proba(X_va_inf); vi = time.perf_counter() - t1
    t2 = time.perf_counter(); lgbm_h_te_pr = lgbm_h.predict_proba(X_te_inf); ti = time.perf_counter() - t2
    rv_lh = evaluate_predictions("Text-Informed LightGBM", y_val, lgbm_h_va_pr.argmax(axis=1) + 1, lgbm_h_va_pr, tr_t, vi, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_lh = evaluate_predictions("Text-Informed LightGBM", y_test, lgbm_h_te_pr.argmax(axis=1) + 1, lgbm_h_te_pr, tr_t, ti, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_TextInformed", "TextInformed_LGBM", rv_lh, rt_lh)
    val_records.append(rv_lh); test_records.append(rt_lh)
    val_probas_store["TextInformed_LGBM"] = lgbm_h_va_pr; test_probas_store["TextInformed_LGBM"] = lgbm_h_te_pr
    print(f"     Val MF1={rv_lh['macro_f1']:.4f} | Test MF1={rt_lh['macro_f1']:.4f} | Test Acc={rt_lh['accuracy']:.4f}", flush=True)

    print("  -> Training Text-Informed XGBoost...", flush=True)
    t0 = time.perf_counter()
    xgb_h = XGBClassifier(**xgb_params, tree_method="hist", eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0)
    xgb_h.fit(X_tr_inf, y_train - 1)
    tr_t = time.perf_counter() - t0
    t1 = time.perf_counter(); xgb_h_va_pr = xgb_h.predict_proba(X_va_inf); vi = time.perf_counter() - t1
    t2 = time.perf_counter(); xgb_h_te_pr = xgb_h.predict_proba(X_te_inf); ti = time.perf_counter() - t2
    rv_xh = evaluate_predictions("Text-Informed XGBoost", y_val, xgb_h_va_pr.argmax(axis=1) + 1, xgb_h_va_pr, tr_t, vi, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_xh = evaluate_predictions("Text-Informed XGBoost", y_test, xgb_h_te_pr.argmax(axis=1) + 1, xgb_h_te_pr, tr_t, ti, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_TextInformed", "TextInformed_XGB", rv_xh, rt_xh)
    val_records.append(rv_xh); test_records.append(rt_xh)
    val_probas_store["TextInformed_XGB"] = xgb_h_va_pr; test_probas_store["TextInformed_XGB"] = xgb_h_te_pr
    print(f"     Val MF1={rv_xh['macro_f1']:.4f} | Test MF1={rt_xh['macro_f1']:.4f} | Test Acc={rt_xh['accuracy']:.4f}", flush=True)

    print("  -> Training Text-Informed CatBoost...", flush=True)
    t0 = time.perf_counter()
    cb_h = CatBoostClassifier(**cb_params, loss_function="MultiClass", random_seed=SEED, thread_count=-1, verbose=0)
    cb_h.fit(X_tr_inf, y_train)
    tr_t = time.perf_counter() - t0
    t1 = time.perf_counter(); cb_h_va_pr = cb_h.predict_proba(X_va_inf); vi = time.perf_counter() - t1
    t2 = time.perf_counter(); cb_h_te_pr = cb_h.predict_proba(X_te_inf); ti = time.perf_counter() - t2
    rv_ch = evaluate_predictions("Text-Informed CatBoost", y_val, cb_h_va_pr.argmax(axis=1) + 1, cb_h_va_pr, tr_t, vi, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_ch = evaluate_predictions("Text-Informed CatBoost", y_test, cb_h_te_pr.argmax(axis=1) + 1, cb_h_te_pr, tr_t, ti, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_TextInformed", "TextInformed_CatBoost", rv_ch, rt_ch)
    val_records.append(rv_ch); test_records.append(rt_ch)
    val_probas_store["TextInformed_CatBoost"] = cb_h_va_pr; test_probas_store["TextInformed_CatBoost"] = cb_h_te_pr
    print(f"     Val MF1={rv_ch['macro_f1']:.4f} | Test MF1={rt_ch['macro_f1']:.4f} | Test Acc={rt_ch['accuracy']:.4f}", flush=True)

    print("  -> Training Text-Informed PyTorch Residual MLP...", flush=True)
    mlp_va_pr, mlp_te_pr, mlp_tr_t, mlp_inf_t = fit_predict_mlp(X_tr_inf, y_train, X_va_inf, y_val, X_te_inf, seed=SEED)
    rv_mh = evaluate_predictions("Text-Informed PyTorch MLP", y_val, mlp_va_pr.argmax(axis=1) + 1, mlp_va_pr, mlp_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_mh = evaluate_predictions("Text-Informed PyTorch MLP", y_test, mlp_te_pr.argmax(axis=1) + 1, mlp_te_pr, mlp_tr_t, mlp_inf_t, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_TextInformed", "TextInformed_MLP", rv_mh, rt_mh)
    val_records.append(rv_mh); test_records.append(rt_mh)
    val_probas_store["TextInformed_MLP"] = mlp_va_pr; test_probas_store["TextInformed_MLP"] = mlp_te_pr
    print(f"     Val MF1={rv_mh['macro_f1']:.4f} | Test MF1={rt_mh['macro_f1']:.4f} | Test Acc={rt_mh['accuracy']:.4f}", flush=True)

    # Check Cleanlab on Text-Informed LightGBM (Val-only check!)
    print("  -> Testing Cleanlab on Text-Informed LightGBM (Val check)...", flush=True)
    _, y_clean_cl, _ = run_cleanlab_cleaning(X_tr_struct, y_train, seed=SEED)
    # Use clean mask from cleanlab
    from cleanlab.filter import find_label_issues
    y_zero = y_train - 1
    oof_cl = np.clip(text_oof, 1e-6, 1.0)
    oof_cl /= oof_cl.sum(axis=1, keepdims=True)
    issues_txt = find_label_issues(labels=y_zero, pred_probs=oof_cl, return_indices_ranked_by="self_confidence", filter_by="prune_by_noise_rate", n_jobs=1)
    keep_cl = np.ones(len(y_train), dtype=bool)
    keep_cl[issues_txt] = False
    t0 = time.perf_counter()
    lgbm_cl = LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=8, verbose=-1)
    lgbm_cl.fit(X_tr_inf[keep_cl], y_train[keep_cl])
    tr_t_cl = time.perf_counter() - t0
    cl_va_pr = lgbm_cl.predict_proba(X_va_inf)
    cl_te_pr = lgbm_cl.predict_proba(X_te_inf)
    rv_cl = evaluate_predictions("Text-Informed LightGBM + Cleanlab", y_val, cl_va_pr.argmax(axis=1) + 1, cl_va_pr, tr_t_cl, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_cl = evaluate_predictions("Text-Informed LightGBM + Cleanlab", y_test, cl_te_pr.argmax(axis=1) + 1, cl_te_pr, tr_t_cl, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_Cleanlab", "TextInformed_LGBM_Cleanlab", rv_cl, rt_cl, f"removed={len(issues_txt)}")
    print(f"     Cleanlab removed {len(issues_txt)} -> Val MF1={rv_cl['macro_f1']:.4f} (vs {rv_lh['macro_f1']:.4f} uncleaned)", flush=True)

    # ------------------------------------------------------------------
    # STEP 4: Multi-Model Hybrid Ensemble + Phase 6 Macro-F1 Optimization
    # ------------------------------------------------------------------
    print("\n[STEP 4] Phase 5/6: Multi-Model Fusion, Hierarchical & Class-Multiplier Optimization...", flush=True)
    comp_names = ["BranchA_Text", "TextInformed_LGBM", "TextInformed_XGB", "TextInformed_CatBoost", "TextInformed_MLP"]
    val_stack = np.stack([val_probas_store[k] for k in comp_names], axis=-1)
    test_stack = np.stack([test_probas_store[k] for k in comp_names], axis=-1)

    def _neg_blend_f1(w_raw: np.ndarray) -> float:
        w = np.exp(w_raw) / np.sum(np.exp(w_raw))
        comb = np.tensordot(val_stack, w, axes=([-1], [0]))
        return -float(f1_score(y_val, comb.argmax(axis=1) + 1, labels=NOVA_CLASSES, average="macro", zero_division=0))

    opt_w = minimize(_neg_blend_f1, np.zeros(len(comp_names)), method="Nelder-Mead", options={"maxiter": 400})
    w_blend = np.exp(opt_w.x) / np.sum(np.exp(opt_w.x))
    blend_dict = {k: round(float(w), 4) for k, w in zip(comp_names, w_blend)}
    hyperparams_used["hybrid_5model_weights"] = blend_dict

    ens5_va_pr = np.tensordot(val_stack, w_blend, axes=([-1], [0]))
    ens5_te_pr = np.tensordot(test_stack, w_blend, axes=([-1], [0]))
    tot_tr_t = sum(r["train_time_sec"] for r in [rv_lh, rv_xh, rv_ch, rv_mh, best_text_rv])
    rv_e5 = evaluate_predictions("Hybrid 5-Model Blend (Text+LGBM+XGB+CB+MLP)", y_val, ens5_va_pr.argmax(axis=1) + 1, ens5_va_pr, tot_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_e5 = evaluate_predictions("Hybrid 5-Model Blend (Text+LGBM+XGB+CB+MLP)", y_test, ens5_te_pr.argmax(axis=1) + 1, ens5_te_pr, tot_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase5_Ensemble", "Hybrid_5Model_Blend", rv_e5, rt_e5, json.dumps(blend_dict))
    val_records.append(rv_e5); test_records.append(rt_e5)
    val_probas_store["Hybrid_5Model_Blend"] = ens5_va_pr; test_probas_store["Hybrid_5Model_Blend"] = ens5_te_pr
    print(f"  5-Model Hybrid Blend weights: {blend_dict}", flush=True)
    print(f"  -> Val MF1={rv_e5['macro_f1']:.4f} | Test MF1={rt_e5['macro_f1']:.4f} | Test Acc={rt_e5['accuracy']:.4f}", flush=True)

    # Phase 6.1: Class Weighting Comparison on Text-Informed LightGBM (Val only)
    for cw_name, sw_mode in [("SqrtBalanced", "sqrt_balanced"), ("FullBalanced", "balanced")]:
        sw = np.sqrt(compute_sample_weight("balanced", y_train)) if sw_mode == "sqrt_balanced" else compute_sample_weight("balanced", y_train)
        t0 = time.perf_counter()
        c_cw = LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=8, verbose=-1)
        c_cw.fit(X_tr_inf, y_train, sample_weight=sw)
        tr_t_cw = time.perf_counter() - t0
        p_va_cw = c_cw.predict_proba(X_va_inf)
        p_te_cw = c_cw.predict_proba(X_te_inf)
        rv_cw = evaluate_predictions(f"TextInformed_LGBM ({cw_name})", y_val, p_va_cw.argmax(axis=1) + 1, p_va_cw, tr_t_cw, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
        rt_cw = evaluate_predictions(f"TextInformed_LGBM ({cw_name})", y_test, p_te_cw.argmax(axis=1) + 1, p_te_cw, tr_t_cw, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
        _log_exp(exp_log, "Phase6_ClassWeight", cw_name, rv_cw, rt_cw)
        print(f"  ClassWeight {cw_name:14s} -> Val MF1={rv_cw['macro_f1']:.4f} | Test MF1={rt_cw['macro_f1']:.4f}", flush=True)

    # Phase 6.3: Hierarchical 2-Stage Classification (NOVA 4 vs 1-3, then 1 vs 2 vs 3)
    print("  -> Testing 2-Stage Hierarchical Classifier (NOVA 4 vs 1-3, then 1-3)...", flush=True)
    t0 = time.perf_counter()
    y_bin4 = (y_train == 4).astype(int)
    clf_s1 = LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=8, verbose=-1)
    clf_s1.fit(X_tr_inf, y_bin4)
    mask_123 = y_train != 4
    clf_s2 = LGBMClassifier(**lgbm_params, random_state=SEED, n_jobs=8, verbose=-1)
    clf_s2.fit(X_tr_inf[mask_123], y_train[mask_123])
    tr_t_hier = time.perf_counter() - t0

    def _hier_proba(X_mat: np.ndarray) -> np.ndarray:
        p1 = clf_s1.predict_proba(X_mat)  # col 0 = P(<=3), col 1 = P(4)
        p2 = clf_s2.predict_proba(X_mat)  # cols for 1, 2, 3
        p_123 = p1[:, [0]] * p2
        return np.hstack([p_123, p1[:, [1]]])

    h_va_pr = _hier_proba(X_va_inf)
    h_te_pr = _hier_proba(X_te_inf)
    rv_hier = evaluate_predictions("Hierarchical 2-Stage LGBM", y_val, h_va_pr.argmax(axis=1) + 1, h_va_pr, tr_t_hier, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    rt_hier = evaluate_predictions("Hierarchical 2-Stage LGBM", y_test, h_te_pr.argmax(axis=1) + 1, h_te_pr, tr_t_hier, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase6_Hierarchical", "Hierarchical_2Stage_LGBM", rv_hier, rt_hier)
    val_records.append(rv_hier); test_records.append(rt_hier)
    print(f"     Hierarchical 2-Stage -> Val MF1={rv_hier['macro_f1']:.4f} | Test MF1={rt_hier['macro_f1']:.4f}", flush=True)

    # Phase 6.2: Constrained Class-Multiplier Optimization via 5-fold CV inside val_bench (unbiased!)
    print("  -> Optimizing Constrained Class Multipliers via 5-fold CV on val_bench...", flush=True)
    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    val_groups = val_raw["split_group_id"].to_numpy()
    oof_adj_preds = np.zeros_like(y_val)
    fold_mults = []
    for tr_v, va_v in sgkf_val.split(ens5_va_pr, y_val, val_groups):
        w_f = optimize_class_multipliers(y_val[tr_v], ens5_va_pr[tr_v], bounds=(0.70, 1.45))
        fold_mults.append(w_f)
        oof_adj_preds[va_v] = apply_class_multipliers(ens5_va_pr[va_v], w_f)
    mean_mult = np.mean(fold_mults, axis=0)
    hyperparams_used["class_multipliers_cv_mean"] = [round(float(x), 4) for x in mean_mult]

    rv_adj = evaluate_predictions("Hybrid 5-Model Blend + ThresholdAdj", y_val, oof_adj_preds, ens5_va_pr, tot_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_val")
    te_adj_preds = apply_class_multipliers(ens5_te_pr, mean_mult)
    rt_adj = evaluate_predictions("Hybrid 5-Model Blend + ThresholdAdj", y_test, te_adj_preds, ens5_te_pr, tot_tr_t, 0.0, classes=NOVA_CLASSES, feature_regime="raw_text_packaging")
    _log_exp(exp_log, "Phase6_ThresholdAdj", "Hybrid_5Model_ThresholdAdj", rv_adj, rt_adj, f"mults={np.round(mean_mult, 3).tolist()}")
    val_records.append(rv_adj); test_records.append(rt_adj)
    print(f"     CV-safe Class Multipliers {np.round(mean_mult, 3)} -> Val MF1={rv_adj['macro_f1']:.4f} (vs {rv_e5['macro_f1']:.4f}) | Test MF1={rt_adj['macro_f1']:.4f} | Test Acc={rt_adj['accuracy']:.4f}", flush=True)

    # Save artifacts & test predictions/probabilities
    val_df = results_to_dataframe(val_records)
    test_df = results_to_dataframe(test_records)
    val_df.to_csv(OUT_DIR / "bench_val_results.csv", index=False)
    test_df.to_csv(OUT_DIR / "bench_test_results.csv", index=False)
    pd.DataFrame(exp_log).to_csv(OUT_DIR / "experiment_log_bench.csv", index=False)

    with open(OUT_DIR / "hyperparameters_bench.json", "w", encoding="utf-8") as f:
        json.dump(hyperparams_used, f, indent=2)

    np.savez_compressed(
        OUT_DIR / "test_predictions_and_probas.npz",
        y_test=y_test,
        y_val=y_val,
        test_groups=test_raw["split_group_id"].to_numpy().astype(str),
        p_text_test=test_probas_store["BranchA_Text"],
        p_lgbm_struct_test=test_probas_store["BranchB_LGBM"],
        p_hybrid_soft_test=test_probas_store["Hybrid_SoftVote"],
        p_lgbm_inf_test=test_probas_store["TextInformed_LGBM"],
        p_xgb_inf_test=test_probas_store["TextInformed_XGB"],
        p_cb_inf_test=test_probas_store["TextInformed_CatBoost"],
        p_mlp_inf_test=test_probas_store["TextInformed_MLP"],
        p_ens5_test=ens5_te_pr,
        p_ens5_val=ens5_va_pr,
        pred_ens5_adj_test=te_adj_preds,
    )

    # Save confusion matrix and report for top validation-selected model
    best_val_name = str(val_df.iloc[0]["model"])
    best_rt = [r for r in test_records if r["model"] == best_val_name][0]
    save_model_artifacts(best_rt, OUT_DIR / "confusion_matrices", classes=NOVA_CLASSES)
    plot_confusion_matrix(best_rt["confusion_matrix"], best_val_name, OUT_DIR / "confusion_matrices" / "best_v2_bench_cm.png")

    print("\n" + "=" * 78)
    print("BENCHMARK V2 FINAL TEST SUMMARY (70k train / 20k test, raw_text_packaging)")
    print("Baseline: XGBoost = 0.9036 MF1 / 0.9312 Acc | Old Stacked = 0.9037 MF1 / 0.9323 Acc")
    print("=" * 78)
    for _, row in test_df.iterrows():
        print(
            f"  {row['model']:44s} | Acc={row['accuracy']:.4f} | MF1={row['macro_f1']:.4f} "
            f"({row['macro_f1'] - 0.9037:+.4f}) | AUC={row['roc_auc_ovr_macro']:.4f} | SCER={row['scer']:.4f}"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
