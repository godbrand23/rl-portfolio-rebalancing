"""Reward functions: cost-aware log return or differential Sharpe ratio, minus a turnover penalty.

``net_log_return`` already includes fees and slippage, so costs hit the reward directly.
``turnover_penalty`` is an additional, tunable regulariser against unnecessary trading.
Log utility itself is risk-adjusted: ``E[log(1+r)] ~ mu - sigma^2 / 2``.
"""

from __future__ import annotations

import math

from .config import RewardConfig

_VAR_FLOOR = 1e-8
_DSR_CLIP = 5.0


class RewardFunction:
    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        # Exponential moving estimates of E[R] and E[R^2] for the differential Sharpe ratio.
        self._a = 0.0
        self._b = 4e-4

    def _differential_sharpe(self, simple_return: float) -> float:
        """Moody & Saffell (2001) differential Sharpe ratio, clipped for stability."""
        eta = self.cfg.dsr_eta
        d_a = simple_return - self._a
        d_b = simple_return**2 - self._b
        var = max(self._b - self._a**2, _VAR_FLOOR)
        value = (self._b * d_a - 0.5 * self._a * d_b) / var**1.5
        self._a += eta * d_a
        self._b += eta * d_b
        return max(-_DSR_CLIP, min(_DSR_CLIP, value))

    def __call__(self, net_log_return: float, turnover: float) -> float:
        if self.cfg.kind == "log_return":
            base = self.cfg.scale * net_log_return
        else:
            base = self._differential_sharpe(math.expm1(net_log_return))
        return float(base - self.cfg.scale * self.cfg.turnover_penalty * turnover)
