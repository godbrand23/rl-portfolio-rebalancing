"""Performance metrics computed from net (after-cost) period returns."""

from __future__ import annotations

import numpy as np


def sharpe_ratio(returns: np.ndarray, rf_per_period: float, periods_per_year: int) -> float:
    excess = returns - rf_per_period
    std = excess.std(ddof=1) if len(excess) > 1 else 0.0
    return float(excess.mean() / std * np.sqrt(periods_per_year)) if std > 1e-12 else 0.0


def max_drawdown(returns: np.ndarray) -> float:
    """Largest peak-to-trough loss of the equity curve, as a positive fraction."""
    equity = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return float((1.0 - equity / peak).max())


def compute_metrics(
    net_returns: np.ndarray,
    turnover: np.ndarray,
    costs: np.ndarray,
    rf_per_period: float,
    periods_per_year: int,
) -> dict[str, float]:
    """Summary statistics. ``net_sharpe`` is the project's headline metric.

    ``gross_returns`` undo the cost deduction to show how much friction took away.
    """
    n = len(net_returns)
    gross_returns = (1.0 + net_returns) / (1.0 - costs) - 1.0
    final_value = float(np.prod(1.0 + net_returns))
    ann_return = final_value ** (periods_per_year / n) - 1.0
    ann_vol = float(net_returns.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0
    downside = np.sqrt(np.mean(np.minimum(net_returns - rf_per_period, 0.0) ** 2))
    sortino = (
        float((net_returns.mean() - rf_per_period) / downside * np.sqrt(periods_per_year))
        if downside > 1e-12
        else 0.0
    )
    mdd = max_drawdown(net_returns)
    return {
        "net_sharpe": sharpe_ratio(net_returns, rf_per_period, periods_per_year),
        "gross_sharpe": sharpe_ratio(gross_returns, rf_per_period, periods_per_year),
        "sortino": sortino,
        "ann_return": float(ann_return),
        "ann_vol": ann_vol,
        "max_drawdown": mdd,
        "calmar": float(ann_return / mdd) if mdd > 1e-12 else 0.0,
        "final_value": final_value,
        "avg_turnover": float(turnover.mean()),
        "cost_drag_bps_per_year": float(costs.mean() * periods_per_year * 1e4),
    }
