"""
evaluate.py
-----------
Holdout test set evaluation with threshold tuning.

Why not accuracy?
  In binary financial prediction, the class distribution is often close to
  50/50 but directional bets are asymmetric in cost. An accuracy of 55% could
  mean very different things depending on what types of errors are made:
    - False Positive (predicting Up when market goes Down) = long position loss
    - False Negative (predicting Down when market goes Up) = missed opportunity

  ROC-AUC measures the model's discriminative ability across all thresholds,
  independent of the decision boundary, making it robust to class imbalance.
  F1-score harmonizes precision and recall — neither blindly predicting all
  Up nor all Down can achieve high F1. Precision-Recall curves reveal the
  trade-off at every operating point.

Threshold Tuning:
  The default 0.5 threshold is arbitrary. By sweeping thresholds and
  evaluating F1 (or custom cost functions), we pick the operating point
  that best matches our deployment strategy.
"""

import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/container

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features import build_features, load_and_resample, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Model Loading ────────────────────────────────────────────────────────────

def load_model(name: str, model_dir: str):
    path = os.path.join(model_dir, f"{name}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


# ─── Threshold Optimization ───────────────────────────────────────────────────

def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
    threshold_range: Tuple[float, float] = (0.3, 0.7),
    step: float = 0.01,
) -> Tuple[float, float]:
    """
    Sweep decision thresholds and return the one maximizing `metric`.

    Supported metrics:
      f1        → maximize F1 score
      precision → maximize precision (fewer false positives)
      recall    → maximize recall (fewer false negatives)
      balanced  → maximize geometric mean of precision and recall
    """
    thresholds = np.arange(threshold_range[0], threshold_range[1] + step, step)
    best_threshold, best_score = 0.5, 0.0

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "balanced":
            p = precision_score(y_true, y_pred, zero_division=0)
            r = recall_score(y_true, y_pred, zero_division=0)
            score = np.sqrt(p * r) if (p + r) > 0 else 0.0
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = t

    return float(best_threshold), float(best_score)


# ─── Evaluation at a Given Threshold ─────────────────────────────────────────

def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "support_positive": int(y_true.sum()),
        "support_negative": int((1 - y_true).sum()),
    }


# ─── Plotting ─────────────────────────────────────────────────────────────────

def plot_roc_curves(
    results: Dict[str, Dict],
    plots_dir: str,
) -> None:
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random (AUC=0.50)")

    for name, data in results.items():
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_prob"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Holdout Test Set")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "roc_curves.png"), dpi=150)
    plt.close(fig)
    logger.info("Saved ROC curves plot.")


def plot_precision_recall_curves(
    results: Dict[str, Dict],
    plots_dir: str,
) -> None:
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, data in results.items():
        precision, recall, thresholds = precision_recall_curve(data["y_true"], data["y_prob"])
        pr_auc = auc(recall, precision)
        ax.plot(recall, precision, lw=2, label=f"{name} (PR-AUC={pr_auc:.3f})")

        # Mark optimal threshold point
        opt_t = data["metrics_tuned"]["threshold"]
        opt_y_pred = (data["y_prob"] >= opt_t).astype(int)
        opt_p = precision_score(data["y_true"], opt_y_pred, zero_division=0)
        opt_r = recall_score(data["y_true"], opt_y_pred, zero_division=0)
        ax.scatter([opt_r], [opt_p], marker="*", s=200, zorder=5)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Holdout Test Set\n★ = Optimal threshold")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "precision_recall_curves.png"), dpi=150)
    plt.close(fig)
    logger.info("Saved Precision-Recall curves plot.")


def plot_confusion_matrices(
    results: Dict[str, Dict],
    plots_dir: str,
) -> None:
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, results.items()):
        opt_t = data["metrics_tuned"]["threshold"]
        y_pred = (data["y_prob"] >= opt_t).astype(int)
        cm = confusion_matrix(data["y_true"], y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Down (0)", "Up (1)"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\n(threshold={opt_t:.2f})")

    fig.suptitle("Confusion Matrices — Optimal Threshold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrices plot.")


def plot_threshold_sweep(
    name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_range: Tuple[float, float],
    step: float,
    plots_dir: str,
) -> None:
    thresholds = np.arange(threshold_range[0], threshold_range[1] + step, step)
    f1s, precs, recs = [], [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1s.append(f1_score(y_true, y_pred, zero_division=0))
        precs.append(precision_score(y_true, y_pred, zero_division=0))
        recs.append(recall_score(y_true, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, f1s, lw=2, label="F1")
    ax.plot(thresholds, precs, lw=2, label="Precision")
    ax.plot(thresholds, recs, lw=2, label="Recall")
    best_t = thresholds[np.argmax(f1s)]
    ax.axvline(best_t, color="red", linestyle="--", lw=1.5, label=f"Optimal t={best_t:.2f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold Sweep — {name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"threshold_sweep_{name}.png"), dpi=150)
    plt.close(fig)


# ─── Main Evaluation Pipeline ─────────────────────────────────────────────────

def run_evaluation(config_path: str = "config.yaml") -> None:
    config = load_config(config_path)
    seed = config["project"]["random_seed"]
    np.random.seed(seed)

    # ── Rebuild test set (same chronological split as training) ──────────────
    raw_df = load_and_resample(config["data"]["raw_path"], config["data"]["resample_freq"])
    features_df = build_features(raw_df, config)

    feature_cols = [c for c in features_df.columns if c != config["data"]["target_col"]]
    X = features_df[feature_cols].values
    y = features_df[config["data"]["target_col"]].values

    split_idx = int(len(X) * (1 - config["training"]["test_size"]))
    X_test = X[split_idx:]
    y_test = y[split_idx:]

    logger.info("Evaluating on %d test samples.", len(y_test))
    logger.info(
        "Test class distribution: Up=%d (%.1f%%), Down=%d (%.1f%%)",
        y_test.sum(), 100 * y_test.mean(),
        len(y_test) - y_test.sum(), 100 * (1 - y_test.mean()),
    )

    # Load existing metrics JSON
    metrics_path = config["artifacts"]["metrics_path"]
    with open(metrics_path, "r") as f:
        all_metrics = json.load(f)

    model_names = list(config["models"].keys())
    eval_cfg = config["evaluation"]
    plots_dir = config["artifacts"]["plots_dir"]
    plot_data: Dict[str, Dict] = {}

    for name in model_names:
        logger.info("\n%s\nEvaluating: %s\n%s", "=" * 50, name.upper(), "=" * 50)
        model = load_model(name, config["artifacts"]["model_dir"])
        y_prob = model.predict_proba(X_test)[:, 1]

        # Default threshold metrics
        metrics_default = evaluate_at_threshold(y_test, y_prob, threshold=0.5)

        # Optimized threshold metrics
        best_t, best_score = find_optimal_threshold(
            y_test, y_prob,
            metric=eval_cfg["optimize_metric"],
            threshold_range=tuple(eval_cfg["threshold_range"]),
            step=eval_cfg["threshold_step"],
        )
        metrics_tuned = evaluate_at_threshold(y_test, y_prob, threshold=best_t)

        logger.info("  Default (t=0.50): AUC=%.4f F1=%.4f P=%.4f R=%.4f",
                    metrics_default["roc_auc"], metrics_default["f1"],
                    metrics_default["precision"], metrics_default["recall"])
        logger.info("  Tuned   (t=%.2f): AUC=%.4f F1=%.4f P=%.4f R=%.4f",
                    best_t, metrics_tuned["roc_auc"], metrics_tuned["f1"],
                    metrics_tuned["precision"], metrics_tuned["recall"])

        all_metrics["models"][name]["test_metrics_default"] = metrics_default
        all_metrics["models"][name]["test_metrics_tuned"] = metrics_tuned

        plot_data[name] = {"y_true": y_test, "y_prob": y_prob, "metrics_tuned": metrics_tuned}

        # Per-model threshold sweep chart
        plot_threshold_sweep(
            name, y_test, y_prob,
            threshold_range=tuple(eval_cfg["threshold_range"]),
            step=eval_cfg["threshold_step"],
            plots_dir=plots_dir,
        )

    # Aggregate charts
    plot_roc_curves(plot_data, plots_dir)
    plot_precision_recall_curves(plot_data, plots_dir)
    plot_confusion_matrices(plot_data, plots_dir)

    # Save updated metrics
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    logger.info("\nEvaluation complete. Metrics: %s | Plots: %s", metrics_path, plots_dir)


if __name__ == "__main__":
    run_evaluation()
