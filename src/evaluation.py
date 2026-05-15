"""
evaluation.py
-------------
Evaluation utilities focused on Precision-Recall AUC — the right metric
for highly imbalanced fraud detection (accuracy and ROC-AUC both hide
how poorly a model handles the rare class).

Key functions
-------------
evaluate_model        : full classification report + PR-AUC
plot_precision_recall : PR curve
plot_confusion_matrix : annotated heatmap
plot_threshold_sweep  : F-beta vs threshold (helps choose operating point)
find_best_threshold   : maximise F-beta (beta=2 → recall-weighted)
plot_feature_importance : top-N XGBoost features
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    f1_score,
    fbeta_score,
)
from typing import Optional, Tuple


# ─── Seaborn / matplotlib defaults ────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
FRAUD_COLOR  = "#e74c3c"
LEGIT_COLOR  = "#2ecc71"
HYBRID_COLOR = "#3498db"


# ══════════════════════════════════════════════════════════════════════════════
#  Core evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model",
) -> dict:
    """
    Full evaluation at a given probability threshold.

    Returns a dict with all key metrics.
    """
    y_pred = (y_score >= threshold).astype(int)

    pr_auc  = average_precision_score(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    f2      = fbeta_score(y_true, y_pred, beta=2, zero_division=0)   # recall-weighted

    print(f"\n{'═'*55}")
    print(f"  {model_name}  |  threshold = {threshold:.3f}")
    print(f"{'═'*55}")
    print(f"  PR-AUC  : {pr_auc:.4f}   ← PRIMARY metric")
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  F1      : {f1:.4f}")
    print(f"  F2      : {f2:.4f}   (penalises false negatives 2×)")
    print(f"\n{classification_report(y_true, y_pred, target_names=['Legit','Fraud'], zero_division=0)}")

    return {
        "model": model_name,
        "threshold": threshold,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "f2": f2,
        "y_pred": y_pred,
    }


def find_best_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    beta: float = 2.0,
) -> Tuple[float, float]:
    """
    Sweep thresholds and find the one that maximises F-beta.

    beta=2 → recall counts twice as much as precision.
    In fraud detection we prefer catching every fraudster even at the
    cost of more false alarms.

    Returns (best_threshold, best_fbeta_score)
    """
    thresholds = np.linspace(0.01, 0.99, 300)
    scores = [
        fbeta_score(y_true, (y_score >= t).astype(int), beta=beta, zero_division=0)
        for t in thresholds
    ]
    best_idx = int(np.argmax(scores))
    return thresholds[best_idx], scores[best_idx]


# ══════════════════════════════════════════════════════════════════════════════
#  Plots
# ══════════════════════════════════════════════════════════════════════════════

def plot_class_distribution(y: np.ndarray, title: str = "Class Distribution"):
    counts = pd.Series(y).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3))
    colors = [LEGIT_COLOR, FRAUD_COLOR]
    bars = ax.bar(["Legitimate", "Fraud"], counts.values, color=colors, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"{val:,}", ha="center", va="bottom", fontweight="bold")
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    plt.tight_layout()
    return fig


def plot_precision_recall(
    y_true: np.ndarray,
    scores_dict: dict,          # {"Model Name": score_array, ...}
    save_path: Optional[str] = None,
):
    """Plot PR curves for one or more models on the same axes."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [HYBRID_COLOR, FRAUD_COLOR, "#9b59b6", "#f39c12"]

    for (name, y_score), color in zip(scores_dict.items(), colors):
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ax.plot(recall, precision, lw=2, color=color,
                label=f"{name}  (AP={ap:.3f})")

    baseline = y_true.mean()
    ax.axhline(baseline, color="grey", lw=1.2, ls="--",
               label=f"Random baseline ({baseline:.3f})")

    ax.set_xlabel("Recall  (Coverage of actual frauds)")
    ax.set_ylabel("Precision  (Fraction of flagged txns that are fraud)")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=["Pred Legit", "Pred Fraud"],
        yticklabels=["True Legit", "True Fraud"],
        ax=ax, linewidths=0.5,
    )
    ax.set_title(title)
    tn, fp, fn, tp = cm.ravel()
    ax.set_xlabel(f"FPR={fp/(fp+tn):.3f}  |  FNR={fn/(fn+tp):.3f}")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_threshold_sweep(
    y_true: np.ndarray,
    y_score: np.ndarray,
    beta: float = 2.0,
    save_path: Optional[str] = None,
):
    """Show how Precision, Recall, F-beta change with threshold."""
    thresholds = np.linspace(0.01, 0.99, 200)
    precisions, recalls, fbetas = [], [], []

    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        from sklearn.metrics import precision_score, recall_score
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        fbetas.append(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))

    best_t, best_fb = find_best_threshold(y_true, y_score, beta)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(thresholds, precisions, label="Precision", color=LEGIT_COLOR, lw=1.8)
    ax.plot(thresholds, recalls,   label="Recall",    color=FRAUD_COLOR,  lw=1.8)
    ax.plot(thresholds, fbetas,    label=f"F{beta:.0f}-score", color=HYBRID_COLOR, lw=2.2)
    ax.axvline(best_t, color="black", ls="--", lw=1.5,
               label=f"Best threshold={best_t:.3f}  (F{beta:.0f}={best_fb:.3f})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold Sweep (F{beta:.0f} optimised)")
    ax.legend(loc="center left")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_feature_importance(
    model,                         # fitted XGBClassifier
    feature_names: list,
    top_n: int = 25,
    save_path: Optional[str] = None,
):
    importances = model.feature_importances_
    idx = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(7, top_n * 0.28 + 1))
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color=HYBRID_COLOR, edgecolor="white",
    )
    ax.set_xlabel("Feature Importance (gain)")
    ax.set_title(f"Top-{top_n} XGBoost Feature Importances")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_anomaly_score_distribution(
    if_scores: np.ndarray,
    y_true: np.ndarray,
    save_path: Optional[str] = None,
):
    """Visualise separation of IF anomaly scores by true class."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(if_scores[y_true == 0], bins=80, alpha=0.6,
            color=LEGIT_COLOR, label="Legitimate", density=True)
    ax.hist(if_scores[y_true == 1], bins=80, alpha=0.7,
            color=FRAUD_COLOR,  label="Fraud",     density=True)
    ax.set_xlabel("Isolation Forest Anomaly Score (normalised)")
    ax.set_ylabel("Density")
    ax.set_title("Anomaly Score Distribution by Class")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
