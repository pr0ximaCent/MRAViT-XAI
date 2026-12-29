"""Figures for a finished run."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

# Colour-blind-safe order, never cycled.
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a63d2", "#b5446e"]


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_curves(log, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, name, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        for part, colour in (("train", COLOURS[0]), ("val", COLOURS[1])):
            ax.plot(log["epoch"], log[f"{part}_{name}"], color=colour, lw=2,
                    label="Training" if part == "train" else "Validation")
        best = log.loc[log["val_acc"].idxmax(), "epoch"]
        ax.axvline(best, color="#888", ls="--", lw=1, label=f"Best epoch ({best})")
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    _save(fig, path)


def plot_confusion(matrix, path):
    values, names = matrix.to_numpy(), list(matrix.columns)
    share = values / np.maximum(values.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", color="white" if share[i, j] > 0.5 else "#222")
    ax.set_xticks(range(len(names)), names, rotation=20)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    ax.spines[:].set_visible(False)
    _save(fig, path)


def plot_roc(labels, probs, classes, path):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for i, name in enumerate(classes):
        truth = labels == i
        if truth.all() or not truth.any():
            continue
        fpr, tpr, _ = roc_curve(truth, probs[:, i])
        ax.plot(fpr, tpr, lw=2, color=COLOURS[i % len(COLOURS)], label=f"{name} ({auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="#888", ls="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, one class vs rest")
    ax.legend(title="Class (AUC)", frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)
