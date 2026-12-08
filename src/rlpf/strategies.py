"""Trading strategies sharing one interface: baselines and wrapped RL policies.

A strategy maps ``(t, current_weights, data)`` to target weights (risky assets then cash).
Strategies may only use information available at close ``t``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .features import MarketData
from .observation import build_observation
from .simulator import softmax_weights

log = logging.getLogger(__name__)


def equal_risky_weights(n_assets: int) -> np.ndarray:
    w = np.zeros(n_assets + 1)
    w[:n_assets] = 1.0 / n_assets
    return w


class Strategy(ABC):
    name: str

    def reset(self) -> None:  # noqa: B027 - optional hook
        """Clear internal state before a new backtest."""

    @abstractmethod
    def act(self, t: int, weights: np.ndarray, data: MarketData) -> np.ndarray: ...


class BuyAndHold(Strategy):
    """Buy an equal-weight basket once, then never trade."""

    name = "Buy & Hold"

    def __init__(self) -> None:
        self._started = False

    def reset(self) -> None:
        self._started = False

    def act(self, t: int, weights: np.ndarray, data: MarketData) -> np.ndarray:
        if not self._started:
            self._started = True
            return equal_risky_weights(data.n_assets)
        return weights.copy()


class EqualWeight(Strategy):
    """Fixed-schedule rebalancing back to equal weights every ``rebalance_every`` periods."""

    def __init__(self, rebalance_every: int = 21) -> None:
        self.rebalance_every = rebalance_every
        self.name = "Equal Weight"
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def act(self, t: int, weights: np.ndarray, data: MarketData) -> np.ndarray:
        due = self._step % self.rebalance_every == 0
        self._step += 1
        return equal_risky_weights(data.n_assets) if due else weights.copy()


def solve_mean_variance(
    mu: np.ndarray, cov: np.ndarray, risk_aversion: float
) -> np.ndarray | None:
    """Long-only, fully invested mean-variance weights; ``None`` if the solver fails."""
    n = len(mu)

    def objective(w: np.ndarray) -> float:
        return float(-(mu @ w) + 0.5 * risk_aversion * w @ cov @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return -mu + risk_aversion * cov @ w

    res = minimize(
        objective,
        np.full(n, 1.0 / n),
        jac=gradient,
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        method="SLSQP",
        options={"maxiter": 300, "ftol": 1e-12},
    )
    if not res.success:
        return None
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


class MarkowitzMeanVariance(Strategy):
    """Rolling-window Markowitz mean-variance optimisation (long-only, cash allowed).

    Means are sample means; covariance uses Ledoit-Wolf shrinkage. Inputs are annualised for
    solver conditioning. Rebalances every ``rebalance_every`` periods.
    """

    def __init__(
        self, window: int = 126, risk_aversion: float = 3.0, rebalance_every: int = 21
    ) -> None:
        self.window = window
        self.risk_aversion = risk_aversion
        self.rebalance_every = rebalance_every
        self.name = "Markowitz MVO"
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def act(self, t: int, weights: np.ndarray, data: MarketData) -> np.ndarray:
        due = self._step % self.rebalance_every == 0
        self._step += 1
        if not due:
            return weights.copy()
        lo = t - self.window + 1
        if lo < 1:  # not enough history yet
            return equal_risky_weights(data.n_assets)

        hist = data.asset_returns[lo : t + 1]
        n = data.n_assets
        ann = data.periods_per_year
        mu = np.append(hist.mean(axis=0), data.cash_return) * ann
        cov = np.zeros((n + 1, n + 1))
        cov[:n, :n] = LedoitWolf().fit(hist).covariance_ * ann
        w = solve_mean_variance(mu, cov, self.risk_aversion)
        if w is None:
            log.warning("Markowitz solver failed at t=%d; holding current weights", t)
            return weights.copy()
        return w


class PolicyStrategy(Strategy):
    """Wrap a trained policy: observation -> raw action -> softmax weights."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        lookback: int,
        action_scale: float,
        name: str = "RL policy",
    ) -> None:
        self.predict_fn = predict_fn
        self.lookback = lookback
        self.action_scale = action_scale
        self.name = name

    def act(self, t: int, weights: np.ndarray, data: MarketData) -> np.ndarray:
        obs = build_observation(data.features, t, self.lookback, weights)
        return softmax_weights(self.predict_fn(obs), self.action_scale)
