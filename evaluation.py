"""Shared evaluation and artifact-saving code for all experiments."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

RESULTS_DIR = "results"
# Kept separate from the original Week 2 results.csv because this file adds
# a resolution column and reruns the 28x28 baseline for a fair comparison.
CSV_PATH = os.path.join(RESULTS_DIR, "resolution_results.csv")
FIELDS = [
    "resolution", "model", "config", "params", "seed", "split",
    "accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp",
]


def compute_metrics(y_true, y_pred) -> dict:
    """Calculate metrics; pneumonia (label 1) is the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def log_result(model, config, params, seed, split, metrics, resolution=28) -> None:
    """Append one metric row to results/resolution_results.csv."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    new_file = not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0
    row = {
        "resolution": int(resolution),
        "model": model,
        "config": config,
        "params": params,
        "seed": int(seed),
        "split": split,
        **metrics,
    }
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_confusion_matrix(y_true, y_pred, title, filename) -> None:
    """Save a 2x2 confusion-matrix image under results/confusion/."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal", "Pneumonia"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Normal", "Pneumonia"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out_dir = os.path.join(RESULTS_DIR, "confusion")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, filename), dpi=150)
    plt.close(fig)


def save_predictions(model, config, resolution, seed, split, y_true, y_pred) -> str:
    """Save per-image predictions for later paired error/statistical analysis."""
    out_dir = os.path.join(RESULTS_DIR, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    filename = f"{model}_{config}_{resolution}x{resolution}_{split}_seed{seed}.npz"
    path = os.path.join(out_dir, filename)
    np.savez_compressed(
        path,
        image_index=np.arange(len(y_true), dtype=np.int32),
        y_true=np.asarray(y_true, dtype=np.int8),
        y_pred=np.asarray(y_pred, dtype=np.int8),
    )
    return path
