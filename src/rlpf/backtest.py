"""Run any strategy through the cost simulator on a chosen split."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .features import MarketData
from .metrics import compute_metrics
from .simulator import step_portfolio
from .strategies import Strategy


@dataclass
class BacktestResult:
    name: str
    dates: pd.DatetimeIndex
    net_returns: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    weights: np.ndarray  # (steps, n_assets + 1) target weights chosen at each step

    @property
    def equity(self) -> np.ndarray:
        return np.cumprod(1.0 + self.net_returns)


def _sanitize(target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Strategy returned non-finite weights")
    target = np.clip(target, 0.0, None)
    total = target.sum()
    if total <= 0.0:
        raise ValueError("Strategy returned weights that sum to zero")
    return target / total


def run_backtest(
    strategy: Strategy, data: MarketData, cfg: Config, split: str = "test"
) -> BacktestResult:
    """Start fully in cash at the split's first decision index and trade through to its end."""
    first = data.first_index(split, cfg.features.lookback)
    end = data.split_bounds(split)[1]
    n = data.n_assets
    weights = np.zeros(n + 1)
    weights[-1] = 1.0
    strategy.reset()

    net, turnover, costs, chosen = [], [], [], []
    for t in range(first, end - 1):
        target = _sanitize(strategy.act(t, weights, data))
        period = np.append(data.asset_returns[t + 1], data.cash_return)
        out = step_portfolio(weights, target, period, cfg.costs.rate)
        net.append(out.growth - 1.0)
        turnover.append(out.turnover)
        costs.append(out.cost)
        chosen.append(target)
        weights = out.weights

    return BacktestResult(
        name=strategy.name,
        dates=data.dates[first + 1 : end],
        net_returns=np.array(net),
        turnover=np.array(turnover),
        costs=np.array(costs),
        weights=np.array(chosen),
    )


def summarize(result: BacktestResult, data: MarketData) -> dict[str, float]:
    return compute_metrics(
        result.net_returns, result.turnover, result.costs, data.cash_return, data.periods_per_year
    )


def metrics_table(results: Iterable[BacktestResult], data: MarketData) -> pd.DataFrame:
    rows = {r.name: summarize(r, data) for r in results}
    return pd.DataFrame(rows).T
