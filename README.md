# mlops-crypto — Containerized Time-Series ML Pipeline for Crypto Direction Forecasting

> **"Built an end-to-end containerized time-series ML pipeline with walk-forward validation and threshold calibration to predict next-day price movement."**

---

## Problem Statement

Predicting whether a cryptocurrency will close higher or lower tomorrow is a binary classification problem over financial time-series data. Naive ML approaches applied to time-series fail silently — random shuffling leaks future information into training, leading to optimistic metrics that collapse in live deployment. This project implements a production-quality pipeline that addresses these failure modes explicitly.

---

## Why Time-Series Validation Matters

Standard k-fold cross-validation randomly assigns observations to train/test folds, causing **temporal leakage**: the model may train on data from 2024 to predict an event in 2023. This produces inflated cross-validation scores that are meaningless in deployment.

This pipeline uses **walk-forward (expanding window) validation**:

```
Fold 1:  Train [Jan–Mar]   → Test [Apr]
Fold 2:  Train [Jan–Apr]   → Test [May]
Fold 3:  Train [Jan–May]   → Test [Jun]
         ...
```

Each fold trains only on data available before the test period, exactly matching real deployment conditions. A final chronological holdout set (the most recent 20% of all data) is reserved entirely and never touched during training or validation.

---

## Architecture

```
mlops-crypto/
│
├── data/
│   ├── raw_ohlcv.csv          ← Input: hourly OHLCV data
│   └── processed_features.csv ← Output: engineered features
│
├── src/
│   ├── features.py            ← OHLCV → technical indicator features
│   ├── train.py               ← Walk-forward CV + model training
│   ├── evaluate.py            ← Holdout evaluation + threshold tuning
│   ├── predict.py             ← Inference: next-day direction prediction
│   └── models/                ← Serialized .pkl model artifacts
│
├── logs/
│   ├── metrics.json           ← All CV + test metrics
│   └── plots/                 ← ROC, PR, confusion matrix, threshold sweep
│
├── config.yaml                ← All hyperparameters and paths
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Feature Engineering

All features are computed using **only past data** (strictly backward-looking windows):

| Feature | Description | Leakage Prevention |
|---|---|---|
| `log_return` | Log close return | `shift(1)` on close |
| `sma_{5,10,20}_ratio` | Close / SMA ratio | Rolling backward window |
| `ema_{5,10,20}_ratio` | Close / EMA ratio | Exponential backward window |
| `sma_5_20_cross` | Fast/slow SMA crossover | Ratio of backward SMAs |
| `rolling_vol` | Annualized 10-day volatility | Backward rolling std |
| `rsi` | 14-day RSI | Backward rolling gain/loss |
| `momentum` | 5-day price momentum | `shift(5)` reference |
| `volume_change` | Volume vs rolling mean | Backward rolling mean |
| `log_volume` | Log-transformed volume | Log transformation only |
| `price_range` | (High-Low)/Close | Within-bar calculation |

**Target**: `1` if next-day close > today's close, `0` otherwise. Created via `shift(-1)` which is unknown at inference time — the last row's target is always NaN, confirming no future leakage.

---

## Models

Three models are trained with walk-forward cross-validation:

| Model | Scaling | Notes |
|---|---|---|
| Logistic Regression | StandardScaler | Baseline linear model; `class_weight=balanced` |
| Random Forest | StandardScaler | Ensemble with depth/leaf constraints to reduce overfit |
| Gradient Boosting | StandardScaler | Boosted trees; subsample + min_samples_leaf regularization |

---

## Evaluation Methodology

**Why not accuracy?**

In binary financial prediction, accuracy is misleading:
- A model predicting "Up" every day achieves ~50% accuracy on balanced data — useless.
- Trading strategies care about the *asymmetry* of errors: false positives and false negatives have different costs.

**Metrics used:**

| Metric | Why It Matters |
|---|---|
| **ROC-AUC** | Measures discriminative ability across all thresholds; robust to class imbalance |
| **F1-Score** | Harmonic mean of precision/recall; penalizes both miss types equally |
| **Precision** | Of predicted "Up" signals, how many were correct — trading signal quality |
| **Recall** | Of actual "Up" days, how many were captured — opportunity cost |
| **Confusion Matrix** | Full breakdown of TP/TN/FP/FN at the operating threshold |

**Threshold Tuning:**

The default 0.5 threshold is arbitrary. After training, the pipeline sweeps thresholds from 0.30 to 0.70 and selects the one maximizing F1 (configurable). This operating point is then used consistently for all downstream inference.

---

## How to Run

### Option 1: Docker (Recommended)

```bash
# Build the image
docker build -t mlops-crypto .

# Run the full pipeline (feature engineering → training → evaluation)
docker run --rm \
  -v $(pwd)/logs:/app/logs \
  -v $(pwd)/src/models:/app/src/models \
  mlops-crypto

# Run inference (requires trained models)
docker run --rm \
  -v $(pwd)/logs:/app/logs \
  -v $(pwd)/src/models:/app/src/models \
  mlops-crypto python src/predict.py --model gradient_boosting
```

### Option 2: Local Python

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline steps
python src/features.py          # Engineer features
python src/train.py             # Train with walk-forward CV
python src/evaluate.py          # Evaluate on holdout test set
python src/predict.py           # Predict next day

# Or run with a specific model
python src/predict.py --model random_forest
```

---

## Configuration

All parameters are centralized in `config.yaml`. No magic numbers in code.

```yaml
training:
  n_splits: 5          # Walk-forward CV folds
  test_size: 0.2       # Chronological holdout fraction
  min_train_size: 60   # Minimum days required per fold

evaluation:
  optimize_metric: "f1"            # Threshold tuning objective
  threshold_range: [0.3, 0.7]      # Sweep range
```

---

## Outputs

After running the pipeline:

```
logs/
├── metrics.json              ← Full metrics: CV + holdout, all models, all thresholds
└── plots/
    ├── roc_curves.png                      ← Overlaid ROC curves
    ├── precision_recall_curves.png         ← PR curves with optimal operating points
    ├── confusion_matrices.png              ← Confusion matrices at optimal threshold
    ├── threshold_sweep_logistic_regression.png
    ├── threshold_sweep_random_forest.png
    └── threshold_sweep_gradient_boosting.png

src/models/
├── logistic_regression.pkl
├── random_forest.pkl
├── gradient_boosting.pkl
└── latest_prediction.json    ← Most recent inference output
```

---

## Reproducibility

- Fixed random seed (`config.yaml: random_seed: 42`) applied to NumPy and all models.
- All hyperparameters declared in `config.yaml`.
- Feature pipeline is deterministic given the same input data.
- Model artifacts are versioned by name; metrics are appended to `metrics.json`.

---

## Future Improvements

1. **Feature Store Integration** — Replace CSV-based features with a proper feature store (Feast, Hopsworks) for point-in-time correct feature retrieval.
2. **MLflow / Weights & Biases** — Replace JSON metrics logging with experiment tracking for run comparison and artifact versioning.
3. **Online Learning** — Adapt models incrementally as new data arrives rather than full retraining.
4. **Regime Detection** — Add HMM or change-point detection to identify bull/bear market regimes and train separate models per regime.
5. **Calibration** — Apply Platt scaling or isotonic regression to ensure predicted probabilities are well-calibrated.
6. **CI/CD Pipeline** — GitHub Actions workflow to retrain and evaluate on new data, blocking deployment if AUC degrades below a threshold.
7. **Kubernetes Deployment** — Replace Docker standalone run with a Kubernetes CronJob for daily retraining.

---

## License

MIT
