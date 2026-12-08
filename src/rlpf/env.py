"""Gymnasium portfolio environment.

Timing (no look-ahead): at decision index ``t`` the agent sees features up to close ``t`` and
chooses target weights, which are traded at close ``t``. The reward is earned over ``t -> t+1``.
Episodes always start fully in cash, so the cost of building a position is part of the task.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import Config
from .features import MarketData
from .observation import build_observation, observation_size
from .reward import RewardFunction
from .simulator import softmax_weights, step_portfolio


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, data: MarketData, cfg: Config, split: str = "train", random_start: bool = True
    ) -> None:
        super().__init__()
        self.data = data
        self.cfg = cfg
        self.lookback = cfg.features.lookback
        self.random_start = random_start
        self._first = data.first_index(split, self.lookback)
        self._end = data.split_bounds(split)[1]
        if self._end - self._first < 3:
            raise ValueError(f"Split '{split}' is too short for the chosen lookback")

        n = data.n_assets
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n + 1,), dtype=np.float32)
        size = observation_size(self.lookback, n, data.n_features)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)

        self._reward_fn = RewardFunction(cfg.reward)
        self._t = self._first
        self._steps = 0
        self._length = 0
        self._weights = self._cash_weights()
        self._value = 1.0

    def _cash_weights(self) -> np.ndarray:
        w = np.zeros(self.data.n_assets + 1)
        w[-1] = 1.0
        return w

    def _obs(self) -> np.ndarray:
        return build_observation(self.data.features, self._t, self.lookback, self._weights)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        max_steps = self._end - 1 - self._first
        length = min(self.cfg.env.episode_length, max_steps) if self.random_start else max_steps
        if self.random_start and length < max_steps:
            self._t = int(self.np_random.integers(self._first, self._end - length))
        else:
            self._t = self._first
        self._length = length
        self._steps = 0
        self._weights = self._cash_weights()
        self._value = 1.0
        self._reward_fn.reset()
        return self._obs(), {"portfolio_value": self._value}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        target = softmax_weights(action, self.cfg.env.action_scale)
        period = np.append(self.data.asset_returns[self._t + 1], self.data.cash_return)
        out = step_portfolio(self._weights, target, period, self.cfg.costs.rate)

        net_log_return = float(np.log(out.growth))
        reward = self._reward_fn(net_log_return, out.turnover)
        self._value *= out.growth
        self._weights = out.weights
        self._t += 1
        self._steps += 1

        truncated = self._steps >= self._length
        info = {
            "net_log_return": net_log_return,
            "turnover": out.turnover,
            "cost": out.cost,
            "portfolio_value": self._value,
        }
        return self._obs(), reward, False, truncated, info
