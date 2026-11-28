"""Visualization utilities for EDA, model comparison, confusion matrices, and extra analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

NOVA_NAMES = {
    1: "NOVA 1\n(Unprocessed)",
    2: "NOVA 2\n(Culinary Ingr.)",
    3: "NOVA 3\n(Processed)",
    4: "NOVA 4\n(Ultra-Processed)",
}


def plot_nova_distribution(counts: pd.Series, out_path: Path) -> None:
    """Bar chart of NOVA 1-4 class counts and percentages."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    total = counts.sum()
    labels = [NOVA_NAMES.get(int(k), str(k)) for k in counts.index]
    palette = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    bars = ax.bar(labels, counts.values, color=palette[: len(labels)], edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / total if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("NOVA Group Class Distribution (Valid Labelled Products)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Products")
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_missing_values(missing_pct: pd.Series, out_path: Path) -> None:
    """Horizontal bar chart of missingness percentage across columns."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s = missing_pct.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(5, 0.32 * len(s))))
    ax.barh(s.index, s.values, color="#457b9d", edgecolor="black", linewidth=0.4)
    for i, val in enumerate(s.values):
        ax.text(val + 0.8, i, f"{val:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missing Value Rate Across Packaging Features", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray | Sequence[Sequence[int]],
    model_name: str,
    out_path: Path,
    normalize: bool = True,
) -> None:
    """Plot annotated confusion matrix (row-normalized proportions + raw counts)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            if normalize:
                annot[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({int(cm_arr[i, j]):,})"
            else:
                annot[i, j] = f"{int(cm_arr[i, j]):,}"

    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(
        cm_norm if normalize else cm_arr,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"],
        yticklabels=["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"],
        ax=ax,
        cbar_kws={"label": "Row Recall Proportion" if normalize else "Count"},
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_model_benchmark(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart comparing Macro F1, Weighted F1, Accuracy, and OVR ROC-AUC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = metrics_df.sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.55 * len(df))))
    y = np.arange(len(df))
    h = 0.25
    ax.barh(y - h, df["macro_f1"], height=h, label="Macro F1", color="#e76f51")
    ax.barh(y, df["weighted_f1"], height=h, label="Weighted F1", color="#2a9d8f")
    ax.barh(y + h, df["accuracy"], height=h, label="Accuracy", color="#264653")
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score on Test Set")
    ax.set_title("Model Benchmark Comparison (Ranked by Macro F1)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    for idx, val in enumerate(df["macro_f1"]):
        ax.text(val + 0.01, idx - h, f"{val:.3f}", va="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
