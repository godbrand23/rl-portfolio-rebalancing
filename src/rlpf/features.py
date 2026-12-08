"""Causal technical features, train-only normalisation and the ``MarketData`` container.

Every feature at row ``t`` uses only prices up to and including close ``t`` (no look-ahead).
Normalisation statistics come from the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DataConfig, FeatureConfig

FEATURE_NAMES = ("log_return", "rsi", "macd_hist", "volatility")
CLIP = 5.0


def rsi(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Wilder RSI in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    out = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    out = out.mask(avg_loss.eq(0) & avg_gain.gt(0), 100.0)
    return out.mask(avg_loss.eq(0) & avg_gain.eq(0), 50.0)


def macd_hist(close: pd.DataFrame, fast: int, slow: int, signal: int) -> pd.DataFrame:
    """MACD histogram divided by price, so it is comparable across assets."""
    macd = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    return (macd - macd.ewm(span=signal, adjust=False).mean()) / close


def compute_raw_features(prices: pd.DataFrame, cfg: FeatureConfig) -> np.ndarray:
    """Raw (un-normalised) features with shape ``(T, n_assets, n_features)``."""
    log_ret = np.log(prices).diff()
    frames = (
        log_ret,
        rsi(prices, cfg.rsi_window),
        macd_hist(prices, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal),
        log_ret.rolling(cfg.vol_window).std(),
    )
    return np.stack([f.to_numpy(dtype=np.float64) for f in frames], axis=-1)


@dataclass(frozen=True)
class MarketData:
    """Aligned market arrays plus chronological train/val/test boundaries."""

    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    prices: np.ndarray            # (T, N)
    asset_returns: np.ndarray     # (T, N) simple returns; row t is the return from t-1 to t
    features: np.ndarray          # (T, N, F) normalised, float32
    splits: dict[str, tuple[int, int]]  # name -> [start, end)
    cash_return: float            # per-period risk-free return
    periods_per_year: int

    @property
    def n_assets(self) -> int:
        return self.prices.shape[1]

    @property
    def n_features(self) -> int:
        return self.features.shape[2]

    def split_bounds(self, split: str) -> tuple[int, int]:
        return self.splits[split]

    def first_index(self, split: str, lookback: int) -> int:
        """First decision index with a full lookback window available."""
        return max(self.splits[split][0], lookback - 1)


def prepare_market_data(
    prices: pd.DataFrame, data_cfg: DataConfig, feat_cfg: FeatureConfig
) -> MarketData:
    prices = prices.sort_index().astype(float)
    if prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("Prices must be positive and free of NaNs")

    raw = compute_raw_features(prices, feat_cfg)
    warmup = max(2 * feat_cfg.macd_slow, feat_cfg.vol_window + 1, feat_cfg.rsi_window + 1)
    raw = raw[warmup:]
    prices = prices.iloc[warmup:]
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite features after warm-up")

    dates = pd.DatetimeIndex(prices.index)
    i_train = int(dates.searchsorted(pd.Timestamp(data_cfg.train_end), side="right"))
    i_val = int(dates.searchsorted(pd.Timestamp(data_cfg.val_end), side="right"))
    splits = {"train": (0, i_train), "val": (i_train, i_val), "test": (i_val, len(dates))}
    min_rows = feat_cfg.lookback + 30
    for name, (lo, hi) in splits.items():
        if hi - lo < min_rows:
            raise ValueError(f"Split '{name}' has {hi - lo} rows; need at least {min_rows}")

    train_raw = raw[: splits["train"][1]]
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    features = np.clip((raw - mean) / std, -CLIP, CLIP).astype(np.float32)

    returns = prices.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    cash = (1.0 + data_cfg.risk_free_annual) ** (1.0 / data_cfg.periods_per_year) - 1.0
    return MarketData(
        dates=dates,
        tickers=tuple(prices.columns),
        prices=prices.to_numpy(dtype=np.float64),
        asset_returns=returns,
        features=features,
        splits=splits,
        cash_return=float(cash),
        periods_per_year=data_cfg.periods_per_year,
    )
