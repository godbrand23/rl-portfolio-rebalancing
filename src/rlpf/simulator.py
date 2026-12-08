"""Portfolio dynamics with proportional transaction costs.

Weight vectors have ``n_assets + 1`` entries: risky assets first, **cash last**. They are
non-negative and sum to one (no leverage, no shorting).

Cost model: trading from current drifted weights ``w`` to target weights ``a`` costs
``rate * sum_i |a_i - w_i|`` over the risky legs, as a fraction of portfolio value. Cash is the
counterparty of every trade and is free. ``rate`` combines the fee and linear slippage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax_weights(action: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Map a raw action vector to long-only weights summing to one."""
    z = np.asarray(action, dtype=np.float64) * scale
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def trade_notional(current: np.ndarray, target: np.ndarray) -> float:
    """Traded notional (buys + sells of risky assets) as a fraction of portfolio value."""
    return float(np.abs(target[:-1] - current[:-1]).sum())


@dataclass(frozen=True)
class StepOutcome:
    growth: float        # net portfolio value multiplier over the period
    cost: float          # fraction of value paid in fees and slippage
    turnover: float      # traded notional as a fraction of value
    weights: np.ndarray  # post-return (drifted) weights, ready for the next step


def step_portfolio(
    weights: np.ndarray, target: np.ndarray, period_returns: np.ndarray, cost_rate: float
) -> StepOutcome:
    """Rebalance from ``weights`` to ``target`` at the close, then earn ``period_returns``.

    ``period_returns`` has one entry per risky asset plus the cash return, in that order.
    """
    turnover = trade_notional(weights, target)
    cost = cost_rate * turnover
    gross = float(target @ (1.0 + period_returns))
    if gross <= 0.0:
        raise ValueError("Portfolio value would become non-positive")
    drifted = target * (1.0 + period_returns) / gross
    drifted = np.clip(drifted, 0.0, None)
    drifted /= drifted.sum()
    return StepOutcome(growth=(1.0 - cost) * gross, cost=cost, turnover=turnover, weights=drifted)
