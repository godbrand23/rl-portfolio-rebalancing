"""Price loading: yfinance with on-disk caching, plus a synthetic generator for offline use."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig

log = logging.getLogger(__name__)


def download_prices(tickers: list[str], start: str, end: str, cache_dir: str) -> pd.DataFrame:
    """Adjusted daily closes for ``tickers``, restricted to dates where every ticker trades.

    Crypto trades 7 days a week and equities 5, so rows are aligned to the equity calendar.
    Results are cached as CSV so repeated runs are reproducible and work offline.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{sorted(tickers)}|{start}|{end}".encode()).hexdigest()[:10]
    path = cache / f"prices_{key}.csv"
    if path.exists():
        log.info("Loading cached prices from %s", path)
        return pd.read_csv(path, index_col=0, parse_dates=True)[list(tickers)]

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("yfinance is required to download data: pip install yfinance") from exc

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    if missing:
        raise ValueError(f"No data returned for tickers: {missing}")
    close = close[list(tickers)]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"

    n_before = len(close)
    close = close.dropna(how="any")
    log.info("Aligned to common trading days: %d -> %d rows", n_before, len(close))
    close.to_csv(path)
    return close


def make_synthetic_prices(
    tickers: list[str], start: str, end: str, seed: int = 0
) -> pd.DataFrame:
    """Correlated two-regime (calm/turbulent) geometric random walks.

    For pipeline testing and offline demos only. Results on this data say nothing about real
    markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n_days, n_assets = len(dates), len(tickers)

    stay = np.array([0.99, 0.96])
    regime = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        regime[t] = regime[t - 1] if rng.random() < stay[regime[t - 1]] else 1 - regime[t - 1]

    drift = np.where(regime == 0, 0.0012, -0.0010)[:, None] * np.linspace(1.3, 0.7, n_assets)
    vol = np.where(regime == 0, 1.0, 1.8)[:, None] * np.linspace(0.035, 0.022, n_assets)
    corr = 0.35 + 0.65 * np.eye(n_assets)
    shocks = rng.standard_normal((n_days, n_assets)) @ np.linalg.cholesky(corr).T
    log_ret = drift - 0.5 * vol**2 + vol * shocks
    prices = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(prices, index=dates.rename("date"), columns=list(tickers))


def load_prices(cfg: DataConfig) -> pd.DataFrame:
    if cfg.synthetic:
        log.warning("Using SYNTHETIC prices: for pipeline testing only.")
        return make_synthetic_prices(cfg.tickers, cfg.start, cfg.end)
    return download_prices(cfg.tickers, cfg.start, cfg.end, cfg.cache_dir)
