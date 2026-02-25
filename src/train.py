"""
train.py
--------
Walk-forward cross-validated model training pipeline.

Walk-Forward Validation Design:
  Standard k-fold cross-validation shuffles data randomly, causing
  temporal leakage where future data trains the model used to predict
  the past. We use TimeSeriesSplit which enforces:
    Fold k: train on [0..k], test on [k+1]
  This simulates real deployment: you only know the past.

  Additionally, a held-out chronological test set (the most recent 20%)
  is reserved entirely and never touched during training.
"""

import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure src/ is importable when run from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import build_features, load_and_resample, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Model Definitions ───────────────────────────────────────────────────────

def build_models(config: dict, seed: int) -> Dict[str, Pipeline]:
    """
    Build sklearn Pipelines for each model.

    Logistic Regression requires StandardScaler — financial features have
    very different scales (RSI 0-100, log returns ~0.01).
    Tree-based models are scale-invariant but we still scale for consistency.
    """
    mc = config["models"]
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=mc["logistic_regression"]["C"],
                max_iter=mc["logistic_regression"]["max_iter"],
                class_weight=mc["logistic_regression"]["class_weight"],
                solver=mc["logistic_regression"]["solver"],
                random_state=seed,
            )),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=mc["random_forest"]["n_estimators"],
                max_depth=mc["random_forest"]["max_depth"],
                min_samples_leaf=mc["random_forest"]["min_samples_leaf"],
                class_weight=mc["random_forest"]["class_weight"],
                n_jobs=mc["random_forest"]["n_jobs"],
                random_state=seed,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=mc["gradient_boosting"]["n_estimators"],
                learning_rate=mc["gradient_boosting"]["learning_rate"],
                max_depth=mc["gradient_boosting"]["max_depth"],
                subsample=mc["gradient_boosting"]["subsample"],
                min_samples_leaf=mc["gradient_boosting"]["min_child_weight"],
                random_state=seed,
            )),
        ]),
    }


# ─── Walk-Forward Cross Validation ───────────────────────────────────────────

def walk_forward_cv(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    min_train_size: int,
) -> Dict[str, List[float]]:
    """
    Perform walk-forward (expanding window) cross-validation.

    Each fold:
      - Train: all data up to fold boundary
      - Test: next block only
    This is equivalent to deploying the model month by month,
    retraining on all available history each time.

    Returns per-fold ROC-AUC, F1, Precision, Recall scores.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=None)
    fold_metrics: Dict[str, List[float]] = {
        "roc_auc": [], "f1": [], "precision": [], "recall": []
    }

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
        # Enforce minimum training size to avoid degenerate folds
        if len(train_idx) < min_train_size:
            logger.warning("Fold %d: insufficient training samples (%d). Skipping.",
                           fold_idx, len(train_idx))
            continue

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        fold_metrics["roc_auc"].append(roc_auc_score(y_te, y_prob))
        fold_metrics["f1"].append(f1_score(y_te, y_pred, zero_division=0))
        fold_metrics["precision"].append(precision_score(y_te, y_pred, zero_division=0))
        fold_metrics["recall"].append(recall_score(y_te, y_pred, zero_division=0))

        logger.info(
            "  Fold %d | train=%d test=%d | AUC=%.4f F1=%.4f",
            fold_idx, len(train_idx), len(test_idx),
            fold_metrics["roc_auc"][-1], fold_metrics["f1"][-1],
        )

    return fold_metrics


def summarize_cv(fold_metrics: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean ± std across CV folds."""
    return {
        metric: {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }
        for metric, scores in fold_metrics.items()
        if scores  # skip empty
    }


# ─── Train/Test Split ─────────────────────────────────────────────────────────

def chronological_split(
    X: pd.DataFrame, y: pd.Series, test_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Chronological train/test split — NO shuffling.

    The split is based purely on position in time so the test set always
    represents the most recent period, matching real deployment conditions.
    """
    split_idx = int(len(X) * (1 - test_size))
    logger.info(
        "Chronological split: train rows [0..%d], test rows [%d..%d]",
        split_idx - 1, split_idx, len(X) - 1,
    )
    return (
        X.values[:split_idx], X.values[split_idx:],
        y.values[:split_idx], y.values[split_idx:],
    )


# ─── Model Persistence ───────────────────────────────────────────────────────

def save_model(model: Pipeline, name: str, model_dir: str) -> str:
    """Serialize trained model as .pkl file."""
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(model_dir, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved: %s", path)
    return path


def save_metrics(all_metrics: dict, path: str) -> None:
    """Persist all training metrics to JSON for experiment tracking."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("Metrics saved: %s", path)


# ─── Main Training Pipeline ───────────────────────────────────────────────────

def run_training(config_path: str = "config.yaml") -> None:
    config = load_config(config_path)
    seed = config["project"]["random_seed"]
    np.random.seed(seed)

    # ── 1. Load & Engineer Features ──────────────────────────────────────────
    raw_df = load_and_resample(config["data"]["raw_path"], config["data"]["resample_freq"])
    features_df = build_features(raw_df, config)
    features_df.to_csv(config["data"]["processed_path"])
    logger.info("Class distribution:\n%s", features_df["target"].value_counts())

    feature_cols = [c for c in features_df.columns if c != config["data"]["target_col"]]
    X = features_df[feature_cols]
    y = features_df[config["data"]["target_col"]]

    # ── 2. Chronological Train/Test Split ─────────────────────────────────────
    X_train, X_test, y_train, y_test = chronological_split(X, y, config["training"]["test_size"])

    # ── 3. Build Models ───────────────────────────────────────────────────────
    models = build_models(config, seed)

    all_metrics: Dict[str, Any] = {
        "feature_columns": feature_cols,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_distribution": {
            "train": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
            "test": {str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        },
        "models": {},
    }

    # ── 4. Walk-Forward CV + Fit on Full Train Set ────────────────────────────
    for name, model in models.items():
        logger.info("\n%s\nTraining: %s\n%s", "=" * 50, name.upper(), "=" * 50)

        # Walk-forward CV on training data only — test set untouched
        fold_metrics = walk_forward_cv(
            model=model,
            X=X_train,
            y=y_train,
            n_splits=config["training"]["n_splits"],
            min_train_size=config["training"]["min_train_size"],
        )
        cv_summary = summarize_cv(fold_metrics)

        logger.info("CV Summary for %s:", name)
        for metric, stats in cv_summary.items():
            logger.info("  %s: %.4f ± %.4f", metric, stats["mean"], stats["std"])

        # Retrain on full training set for final evaluation on held-out test
        model.fit(X_train, y_train)
        model_path = save_model(model, name, config["artifacts"]["model_dir"])

        all_metrics["models"][name] = {
            "cv_metrics": cv_summary,
            "model_path": model_path,
        }

    save_metrics(all_metrics, config["artifacts"]["metrics_path"])
    logger.info("\nTraining complete. Run evaluate.py for holdout test evaluation.")


if __name__ == "__main__":
    run_training()
