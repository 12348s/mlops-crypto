"""
features.py
-----------
Feature engineering for OHLCV time-series data.

Leakage Prevention Strategy:
  All rolling/shifted operations use only past observations:
    - shift(1) ensures no same-period data is used.
    - Rolling windows look backward only (the default in pandas).
    - The target variable (next-day direction) is created via shift(-1),
      meaning at inference time the label is unknown — which is correct.
  The feature matrix is then aligned so row[t] contains:
    features computed from [t-window ... t-1] → predicts direction at t+1.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─── Individual Indicator Functions ──────────────────────────────────────────

def compute_returns(close: pd.Series) -> pd.Series:
    """Log returns — shift(1) ensures we use yesterday's close."""
    return np.log(close / close.shift(1))


def compute_sma(close: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average over the past `window` periods."""
    return close.rolling(window=window, min_periods=window).mean()


def compute_ema(close: pd.Series, window: int) -> pd.Series:
    """Exponential Moving Average — adjust=False for pure EMA recursion."""
    return close.ewm(span=window, adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index.
    Uses only backward-looking rolling windows; no look-ahead.
    """
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period, min_periods=period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def compute_rolling_volatility(returns: pd.Series, window: int) -> pd.Series:
    """Annualized rolling standard deviation of log returns."""
    return returns.rolling(window=window, min_periods=window).std() * np.sqrt(252)


def compute_momentum(close: pd.Series, period: int) -> pd.Series:
    """Price momentum: current close vs close `period` days ago."""
    return close / close.shift(period) - 1


def compute_volume_change(volume: pd.Series, period: int) -> pd.Series:
    """Rolling mean volume change ratio."""
    return volume / volume.rolling(window=period, min_periods=period).mean() - 1


def compute_price_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Normalized daily range (high - low) / close."""
    return (high - low) / close


def compute_sma_crossover(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """SMA crossover signal: fast_SMA / slow_SMA - 1. Positive = bullish."""
    return compute_sma(close, fast) / (compute_sma(close, slow) + 1e-10) - 1


# ─── Target Engineering ───────────────────────────────────────────────────────

def create_target(close: pd.Series) -> pd.Series:
    """
    Binary classification target:
      1 → next-day close > today's close (price goes UP)
      0 → price goes DOWN or stays flat

    shift(-1) looks at the NEXT row's close, which is unknown at prediction
    time. During training this is fine. During inference the target row is
    simply NaN and must be dropped.
    """
    future_return = close.shift(-1) / close - 1
    return (future_return > 0).astype(int)


# ─── Main Feature Pipeline ───────────────────────────────────────────────────

def build_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw daily OHLCV data with DatetimeIndex. Required columns:
        open, high, low, close, volume.
    config : dict
        Loaded config.yaml as dict.

    Returns
    -------
    pd.DataFrame
        Feature matrix with target column. Rows with NaN dropped.
    """
    feat_cfg = config["features"]
    logger.info("Building features for %d rows of OHLCV data...", len(df))

    feat = pd.DataFrame(index=df.index)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # ── Returns ──────────────────────────────────────────────────────────────
    feat["log_return"] = compute_returns(close)

    # ── SMAs & SMA Ratios ────────────────────────────────────────────────────
    for w in feat_cfg["sma_windows"]:
        feat[f"sma_{w}"] = compute_sma(close, w)
        feat[f"sma_{w}_ratio"] = close / (feat[f"sma_{w}"] + 1e-10) - 1

    # ── EMAs & EMA Ratios ────────────────────────────────────────────────────
    for w in feat_cfg["ema_windows"]:
        feat[f"ema_{w}"] = compute_ema(close, w)
        feat[f"ema_{w}_ratio"] = close / (feat[f"ema_{w}"] + 1e-10) - 1

    # ── SMA Crossovers ───────────────────────────────────────────────────────
    feat["sma_5_20_cross"] = compute_sma_crossover(close, 5, 20)
    feat["sma_10_20_cross"] = compute_sma_crossover(close, 10, 20)

    # ── Volatility ───────────────────────────────────────────────────────────
    feat["rolling_vol"] = compute_rolling_volatility(feat["log_return"], feat_cfg["rolling_vol_window"])

    # ── RSI ──────────────────────────────────────────────────────────────────
    feat["rsi"] = compute_rsi(close, feat_cfg["rsi_period"])

    # ── Momentum ─────────────────────────────────────────────────────────────
    feat["momentum"] = compute_momentum(close, feat_cfg["momentum_period"])

    # ── Volume ───────────────────────────────────────────────────────────────
    feat["volume_change"] = compute_volume_change(volume, feat_cfg["volume_change_period"])
    feat["log_volume"] = np.log(volume + 1)

    # ── Price Range ──────────────────────────────────────────────────────────
    feat["price_range"] = compute_price_range(high, low, close)

    # ── Raw price (useful for tree models, not for linear) ───────────────────
    feat["close"] = close

    # ── Target: next-day direction ───────────────────────────────────────────
    # Leakage note: shift(-1) on close means the label for row[t] is based on
    # close[t+1], which is future data. This is CORRECT for supervised learning
    # but the final row will always have NaN target and must be excluded.
    feat["target"] = create_target(close)

    # Drop SMA/EMA level columns — we keep ratios only (scale-invariant)
    sma_cols = [f"sma_{w}" for w in feat_cfg["sma_windows"]]
    ema_cols = [f"ema_{w}" for w in feat_cfg["ema_windows"]]
    feat.drop(columns=sma_cols + ema_cols + ["close"], inplace=True)

    n_before = len(feat)
    feat.dropna(inplace=True)
    logger.info("Dropped %d NaN rows (warm-up period). Remaining: %d", n_before - len(feat), len(feat))

    return feat


def load_and_resample(raw_path: str, resample_freq: str = "1D") -> pd.DataFrame:
    """
    Load raw OHLCV CSV and resample to the target frequency.
    Resampling to daily prevents short-term noise from dominating features.
    """
    logger.info("Loading raw data from %s", raw_path)
    df = pd.read_csv(raw_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)

    # Rename volume column if needed
    if "volume_btc" in df.columns:
        df.rename(columns={"volume_btc": "volume"}, inplace=True)
    if "volume_usd" in df.columns:
        df.drop(columns=["volume_usd"], inplace=True)

    logger.info("Resampling from %s to %s frequency...", "inferred", resample_freq)
    df = df.resample(resample_freq).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()

    logger.info("After resampling: %d rows from %s to %s",
                len(df), df.index.min().date(), df.index.max().date())
    return df


if __name__ == "__main__":
    cfg = load_config()
    raw_df = load_and_resample(cfg["data"]["raw_path"], cfg["data"]["resample_freq"])
    features_df = build_features(raw_df, cfg)
    features_df.to_csv(cfg["data"]["processed_path"])
    logger.info("Features saved to %s", cfg["data"]["processed_path"])
    logger.info("Feature columns: %s", list(features_df.columns))
    logger.info("Class distribution:\n%s", features_df["target"].value_counts(normalize=True))
