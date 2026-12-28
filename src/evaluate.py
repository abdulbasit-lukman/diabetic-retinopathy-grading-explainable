"""Ordinal grading metrics and SVG figures.

Quadratic weighted kappa (QWK) is the primary metric: grades are ordered,
so predicting grade 4 for a grade-0 eye is a much worse error than
predicting grade 1, and QWK penalises distant disagreements quadratically
while correcting for chance agreement. Accuracy alone would treat those
two errors as identical and would reward under-calling rare grades.

Referable DR (grade >= 2, i.e. moderate or worse) sensitivity/specificity
is reported because that threshold is the usual screening referral
decision point — it is a research summary here, not a referral rule.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from src.data import GRADE_NAMES, GRADE_SHORT, GRADES


def compute_metrics(y_true, y_prob) -> dict:
    """y_prob: (n, 5) predicted probabilities over grades 0-4."""
    y_true = np.asarray(y_true)
    y_pred = np.argmax(y_prob, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=GRADES)
    per_grade = {}
    for i, grade in enumerate(GRADES):
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_grade[f"grade_{grade}_{GRADE_NAMES[i]}"] = {
            "support": int(cm[i].sum()),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "recall_sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "specificity_one_vs_rest": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        }
    # Referable DR: true grade >= 2 vs predicted grade >= 2.
    ref_true = y_true >= 2
    ref_pred = y_pred >= 2
    tp = int(np.sum(ref_true & ref_pred))
    fn = int(np.sum(ref_true & ~ref_pred))
    fp = int(np.sum(~ref_true & ref_pred))
    tn = int(np.sum(~ref_true & ~ref_pred))
    return {
        "n": int(len(y_true)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, weights="quadratic")
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mean_absolute_grade_error": float(np.mean(np.abs(y_true - y_pred))),
        "within_one_grade_rate": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "per_grade": per_grade,
        "referable_dr_grade_ge_2": {
            "true_referable": int(ref_true.sum()),
            "true_non_referable": int((~ref_true).sum()),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        },
        "confusion_matrix": {
            "labels": GRADE_SHORT,
            "matrix_rows_true_cols_pred": cm.tolist(),
        },
    }


def ordinal_metrics(y_true, y_pred) -> dict:
    """QWK/accuracy/MAE for hard grade predictions (regression comparison)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, weights="quadratic")
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "mean_absolute_grade_error": float(np.mean(np.abs(y_true - y_pred))),
    }


def fig_grade_distribution(splits: dict, path: str):
    """Grouped bars: grade counts per split (splits: name -> records summary)."""
    names = list(splits)
    x = np.arange(len(GRADES))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for k, name in enumerate(names):
        counts = [splits[name][f"grade_{g}"] for g in GRADES]
        bars = ax.bar(x + (k - (len(names) - 1) / 2) * width, counts, width, label=name)
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks(x, GRADE_SHORT, fontsize=8)
    ax.set_ylabel("Images")
    ax.set_title("IDRiD disease-grading grade distribution by split", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_examples_per_grade(examples, path: str):
    """examples: list of (display PIL image, caption), one per grade."""
    n = len(examples)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 2.6))
    for ax, (img, caption) in zip(np.atleast_1d(axes), examples):
        ax.imshow(img)
        ax.set_title(caption, fontsize=8)
        ax.axis("off")
    fig.suptitle("Example fundus photograph per grade (official test split)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_confusion_matrix(metrics, path, title):
    cm = np.array(metrics["confusion_matrix"]["matrix_rows_true_cols_pred"])
    labels = metrics["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks(range(len(labels)), [f"Pred. {c}" for c in labels], fontsize=7.5, rotation=20, ha="left")
    ax.set_yticks(range(len(labels)), [f"True {c}" for c in labels], fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_gradcam(examples, path):
    """examples: list of (display PIL image, cam array, caption).

    Rows: fundus photograph and Grad-CAM overlay. Error examples are
    included deliberately — saliency figures with only successes are
    marketing, not evidence.
    """
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.8))
    axes = np.atleast_2d(axes)
    for j, (img, cam, caption) in enumerate(examples):
        axes[0, j].imshow(img)
        axes[0, j].set_title(caption, fontsize=7.5)
        axes[0, j].axis("off")
        axes[1, j].imshow(img)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, j].axis("off")
    fig.suptitle("Grad-CAM saliency (official test split)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
