"""Evaluation metrics against the original (held-out) labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from . import viz
import matplotlib.pyplot as plt


def cls_report(y_true, y_pred, labels=None) -> dict:
    y_true, y_pred = pd.Series(y_true).astype(str), pd.Series(y_pred).astype(str)
    labels = labels or sorted(set(y_true))
    return {
        "n": int(len(y_true)),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0), 4),
        "cohen_kappa": round(cohen_kappa_score(y_true, y_pred), 4),
        "per_class_f1": dict(zip(labels, np.round(f1_score(y_true, y_pred, labels=labels, average=None,
                                                            zero_division=0), 3).tolist())),
    }


def bootstrap_ci(y_true, y_pred, labels, n=1000, seed=42) -> tuple[float, float]:
    """95% bootstrap CI for macro-F1: small dev sets make point estimates noisy, so we show the spread."""
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true, dtype=str), np.asarray(y_pred, dtype=str)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(yt), len(yt))
        vals.append(f1_score(yt[idx], yp[idx], labels=labels, average="macro", zero_division=0))
    return round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)


def plot_confusion(y_true, y_pred, labels, title, path, normalize=True):
    cm = confusion_matrix(pd.Series(y_true).astype(str), pd.Series(y_pred).astype(str), labels=labels)
    disp = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 2.5, 0.9 * len(labels) + 1.8))
    ax.imshow(disp, cmap=viz.SEQ, vmin=0, vmax=1 if normalize else None)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted (local LLM)")
    ax.set_ylabel("original label")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = disp[i, j]
            ax.text(j, i, f"{v:.0%}\n({cm[i, j]})" if normalize else str(cm[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if (v > 0.55 if normalize else False) else viz.TEXT)
    ax.set_title(title)
    viz.save(fig, path)
