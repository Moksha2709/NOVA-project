"""Evaluation utilities for NOVA group multi-class classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

NOVA_CLASSES = [1, 2, 3, 4]


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) over uniform confidence bins."""
    y_true_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_proba, dtype=float)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1) + 1
    accuracies = (predictions == y_true_arr).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi if i == n_bins - 1 else confidences < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray, classes: list[int] | None = None) -> float:
    """Compute multiclass Brier score: mean squared error between one-hot labels and predicted probabilities."""
    cls_labels = classes or NOVA_CLASSES
    y_bin = label_binarize(np.asarray(y_true, dtype=int), classes=cls_labels)
    y_p = np.asarray(y_proba, dtype=float)
    return float(np.mean(np.sum((y_p - y_bin) ** 2, axis=1)))


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    train_time_sec: float,
    inference_time_sec: float,
    classes: list[int] | None = None,
    feature_regime: str = "strict_packaging",
) -> dict[str, Any]:
    """Compute all required and supplementary classification metrics for a model."""
    cls_labels = classes or NOVA_CLASSES
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=cls_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=cls_labels, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred_arr))
    qwk = float(cohen_kappa_score(y_true_arr, y_pred_arr, weights="quadratic"))
    ordinal_mae = float(np.mean(np.abs(y_true_arr - y_pred_arr)))
    within_one_acc = float(np.mean(np.abs(y_true_arr - y_pred_arr) <= 1))
    scer = float(np.mean(np.abs(y_true_arr - y_pred_arr) >= 2))
    adjacent_err = float(np.mean(np.abs(y_true_arr - y_pred_arr) == 1))

    prec, rec, f1_per_cls, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=cls_labels, zero_division=0
    )
    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=cls_labels)

    macro_ovr_auc = np.nan
    weighted_ovr_auc = np.nan
    brier = np.nan
    ece = np.nan
    logloss_val = np.nan
    nova4_pr_auc = np.nan
    nova4_roc_auc = np.nan
    per_class_auc: dict[int, float] = {}

    if y_proba is not None:
        y_proba_arr = np.asarray(y_proba, dtype=float)
        if y_proba_arr.ndim == 2 and y_proba_arr.shape[1] == len(cls_labels):
            row_sums = np.clip(y_proba_arr.sum(axis=1, keepdims=True), 1e-12, None)
            y_proba_norm = np.clip(y_proba_arr / row_sums, 1e-12, 1.0)
            brier = multiclass_brier_score(y_true_arr, y_proba_norm, cls_labels)
            ece = expected_calibration_error(y_true_arr, y_proba_norm, n_bins=10)
            try:
                logloss_val = float(log_loss(y_true_arr, y_proba_norm, labels=cls_labels))
            except ValueError:
                logloss_val = np.nan
            y_bin = label_binarize(y_true_arr, classes=cls_labels)
            valid_auc_classes = [i for i in range(len(cls_labels)) if len(np.unique(y_bin[:, i])) == 2]
            if len(valid_auc_classes) == len(cls_labels):
                macro_ovr_auc = float(
                    roc_auc_score(
                        y_true_arr,
                        y_proba_norm,
                        labels=cls_labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
                weighted_ovr_auc = float(
                    roc_auc_score(
                        y_true_arr,
                        y_proba_norm,
                        labels=cls_labels,
                        multi_class="ovr",
                        average="weighted",
                    )
                )
            for idx, cls in enumerate(cls_labels):
                if len(np.unique(y_bin[:, idx])) == 2:
                    per_class_auc[cls] = float(roc_auc_score(y_bin[:, idx], y_proba_norm[:, idx]))
                else:
                    per_class_auc[cls] = np.nan
            if 4 in cls_labels:
                n4_idx = cls_labels.index(4)
                if len(np.unique(y_bin[:, n4_idx])) == 2:
                    nova4_pr_auc = float(average_precision_score(y_bin[:, n4_idx], y_proba_norm[:, n4_idx]))
                    nova4_roc_auc = per_class_auc.get(4, np.nan)

    # Binary NOVA 4 error rates
    n4_f1 = float(f1_per_cls[cls_labels.index(4)]) if 4 in cls_labels else np.nan
    y_true_n4 = y_true_arr == 4
    y_pred_n4 = y_pred_arr == 4
    tp4 = int((y_true_n4 & y_pred_n4).sum())
    fn4 = int((y_true_n4 & ~y_pred_n4).sum())
    fp4 = int((~y_true_n4 & y_pred_n4).sum())
    tn4 = int((~y_true_n4 & ~y_pred_n4).sum())
    nova4_fnr = float(fn4 / max(tp4 + fn4, 1))
    nova4_fpr = float(fp4 / max(fp4 + tn4, 1))

    result: dict[str, Any] = {
        "model": model_name,
        "feature_regime": feature_regime,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc_ovr_macro": macro_ovr_auc,
        "roc_auc_ovr_weighted": weighted_ovr_auc,
        "nova4_f1": n4_f1,
        "nova4_roc_auc": nova4_roc_auc,
        "nova4_pr_auc": nova4_pr_auc,
        "nova4_fnr": nova4_fnr,
        "nova4_fpr": nova4_fpr,
        "brier_score": brier,
        "ece": ece,
        "log_loss": logloss_val,
        "mcc": mcc,
        "quadratic_weighted_kappa": qwk,
        "ordinal_mae": ordinal_mae,
        "within_one_accuracy": within_one_acc,
        "scer": scer,
        "adjacent_error_rate": adjacent_err,
        "train_time_sec": float(train_time_sec),
        "inference_time_sec": float(inference_time_sec),
    }

    for idx, cls in enumerate(cls_labels):
        result[f"precision_nova_{cls}"] = float(prec[idx])
        result[f"recall_nova_{cls}"] = float(rec[idx])
        result[f"f1_nova_{cls}"] = float(f1_per_cls[idx])
        result[f"support_nova_{cls}"] = int(support[idx])
        result[f"roc_auc_nova_{cls}"] = per_class_auc.get(cls, np.nan)

    result["confusion_matrix"] = cm.tolist()
    result["classification_report"] = classification_report(
        y_true_arr, y_pred_arr, labels=cls_labels, digits=4, zero_division=0
    )
    return result


def save_model_artifacts(
    result: dict[str, Any],
    cm_dir: Path,
    classes: list[int] | None = None,
) -> None:
    """Persist per-model confusion matrix CSV and detailed JSON report."""
    cm_dir.mkdir(parents=True, exist_ok=True)
    cls_labels = classes or NOVA_CLASSES
    safe_name = (
        result["model"]
        .lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("%", "pct")
    )
    cm_df = pd.DataFrame(
        result["confusion_matrix"],
        index=[f"true_nova_{c}" for c in cls_labels],
        columns=[f"pred_nova_{c}" for c in cls_labels],
    )
    cm_df.to_csv(cm_dir / f"{safe_name}_cm.csv")

    serializable = {k: v for k, v in result.items() if k != "classification_report"}
    with open(cm_dir / f"{safe_name}_report.json", "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def results_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert evaluation result dicts into a clean summary DataFrame sorted by Macro F1."""
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k not in ("confusion_matrix", "classification_report")}
        rows.append(row)
    df = pd.DataFrame(rows)
    if "macro_f1" in df.columns:
        df = df.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    return df
