"""Evaluation utilities for NOVA group multi-class classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

NOVA_CLASSES = [1, 2, 3, 4]


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    train_time_sec: float,
    inference_time_sec: float,
    classes: list[int] | None = None,
) -> dict[str, Any]:
    """Compute all required and extended classification metrics for a model."""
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

    prec, rec, f1_per_cls, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=cls_labels, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=cls_labels)

    macro_ovr_auc = np.nan
    weighted_ovr_auc = np.nan
    per_class_auc: dict[int, float] = {}
    if y_proba is not None:
        y_proba_arr = np.asarray(y_proba, dtype=float)
        try:
            macro_ovr_auc = float(
                roc_auc_score(
                    y_true_arr,
                    y_proba_arr,
                    labels=cls_labels,
                    multi_class="ovr",
                    average="macro",
                )
            )
            weighted_ovr_auc = float(
                roc_auc_score(
                    y_true_arr,
                    y_proba_arr,
                    labels=cls_labels,
                    multi_class="ovr",
                    average="weighted",
                )
            )
            y_bin = label_binarize(y_true_arr, classes=cls_labels)
            for idx, cls in enumerate(cls_labels):
                if len(np.unique(y_bin[:, idx])) == 2:
                    per_class_auc[cls] = float(roc_auc_score(y_bin[:, idx], y_proba_arr[:, idx]))
                else:
                    per_class_auc[cls] = np.nan
        except ValueError:
            pass

    result: dict[str, Any] = {
        "model": model_name,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc_ovr_macro": macro_ovr_auc,
        "roc_auc_ovr_weighted": weighted_ovr_auc,
        "mcc": mcc,
        "quadratic_weighted_kappa": qwk,
        "ordinal_mae": ordinal_mae,
        "within_one_accuracy": within_one_acc,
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
