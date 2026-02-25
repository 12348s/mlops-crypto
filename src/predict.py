"""
predict.py
----------
Inference module for single-row or batch next-day direction prediction.

Design decisions:
  - Loads model by name from disk (pkl) — no retraining at inference time.
  - Reads optimal threshold from saved metrics JSON so predictions are
    consistent with the tuned evaluation configuration.
  - Accepts raw OHLCV data and runs the same feature pipeline — there is
    no separate "inference feature" code path (DRY principle).
  - The final row (most recent date) will have NaN target after feature
    engineering — this is the actual prediction row.
"""

import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features import build_features, load_and_resample, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_model(name: str, model_dir: str):
    path = Path(model_dir) / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run train.py first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def get_optimal_threshold(model_name: str, metrics_path: str) -> float:
    """
    Retrieve the threshold determined during evaluation.
    Falls back to 0.5 if evaluate.py has not been run yet.
    """
    try:
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        threshold = metrics["models"][model_name]["test_metrics_tuned"]["threshold"]
        logger.info("Using tuned threshold for %s: %.2f", model_name, threshold)
        return float(threshold)
    except (KeyError, FileNotFoundError):
        logger.warning("Could not load tuned threshold. Defaulting to 0.5")
        return 0.5


def predict_next_day(
    raw_df: pd.DataFrame,
    config: dict,
    model_name: str = "gradient_boosting",
) -> dict:
    """
    Generate next-day direction prediction from raw OHLCV DataFrame.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Daily OHLCV data with DatetimeIndex. Must contain enough history
        to compute all indicators (at least max_window + buffer rows).
    config : dict
        Loaded config.yaml.
    model_name : str
        One of: logistic_regression, random_forest, gradient_boosting.

    Returns
    -------
    dict with keys:
        prediction_date  : date being predicted (last row date + 1 day)
        direction        : "UP" or "DOWN"
        probability_up   : float, P(next day = up)
        threshold        : float, decision boundary used
        feature_snapshot : dict of feature values used
    """
    features_df = build_features(raw_df, config)
    feature_cols = [c for c in features_df.columns if c != config["data"]["target_col"]]

    # Inference row: last row only (target is NaN — unknown future)
    # We include all rows with valid features regardless of whether target is NaN
    # Feature engineering handles this correctly: the last row has valid features
    # but no target label (which is expected — that's the day we're predicting).
    last_features = features_df[feature_cols].iloc[-1:]
    as_of_date = features_df.index[-1]
    prediction_date = as_of_date + pd.Timedelta(days=1)

    model = load_model(model_name, config["artifacts"]["model_dir"])
    threshold = get_optimal_threshold(model_name, config["artifacts"]["metrics_path"])

    prob_up = float(model.predict_proba(last_features.values)[0, 1])
    direction = "UP" if prob_up >= threshold else "DOWN"

    result = {
        "as_of_date": str(as_of_date.date()),
        "prediction_date": str(prediction_date.date()),
        "model": model_name,
        "direction": direction,
        "probability_up": round(prob_up, 4),
        "probability_down": round(1 - prob_up, 4),
        "threshold": round(threshold, 4),
        "confidence": round(abs(prob_up - threshold) / max(threshold, 1 - threshold), 4),
        "feature_snapshot": {k: round(float(v), 6) for k, v in
                             zip(feature_cols, last_features.values[0])},
    }

    logger.info(
        "\nPrediction for %s | Model: %s\n  Direction: %s | P(Up)=%.4f | Threshold=%.2f",
        prediction_date.date(), model_name, direction, prob_up, threshold,
    )
    return result


def run_batch_prediction(config_path: str = "config.yaml", model_name: str = "gradient_boosting") -> None:
    """
    Run prediction using all available data and print/save result.
    Used as an entry point for the Docker run command.
    """
    config = load_config(config_path)
    raw_df = load_and_resample(config["data"]["raw_path"], config["data"]["resample_freq"])

    result = predict_next_day(raw_df, config, model_name=model_name)

    output = json.dumps(result, indent=2)
    print(output)

    # Also save alongside model artifacts
    pred_path = Path(config["artifacts"]["model_dir"]) / "latest_prediction.json"
    with open(pred_path, "w") as f:
        f.write(output)
    logger.info("Prediction saved to %s", pred_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Next-day crypto direction prediction")
    parser.add_argument("--model", default="gradient_boosting",
                        choices=["logistic_regression", "random_forest", "gradient_boosting"],
                        help="Model to use for prediction")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    run_batch_prediction(config_path=args.config, model_name=args.model)
