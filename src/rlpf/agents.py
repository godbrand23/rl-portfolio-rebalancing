"""DDPG / SAC training with Stable-Baselines3 and validation-based model selection.

Stable-Baselines3 and torch are imported lazily so the rest of the package (data, simulator,
baselines, backtests) works without them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import run_backtest, summarize
from .config import Config
from .features import MarketData
from .strategies import PolicyStrategy

log = logging.getLogger(__name__)

ALGOS = ("sac", "ddpg")


def build_model(algo: str, env: Any, cfg: Config, seed: int) -> Any:
    """Create an SB3 model. SAC uses automatic entropy tuning; DDPG uses Gaussian noise."""
    from stable_baselines3 import DDPG, SAC
    from stable_baselines3.common.noise import NormalActionNoise

    t = cfg.train
    common: dict[str, Any] = {
        "policy": "MlpPolicy",
        "env": env,
        "learning_rate": t.learning_rate,
        "buffer_size": t.buffer_size,
        "learning_starts": t.learning_starts,
        "batch_size": t.batch_size,
        "tau": t.tau,
        "gamma": t.gamma,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_kwargs": {"net_arch": list(t.net_arch)},
        "seed": seed,
        "device": t.device,
        "verbose": 0,
    }
    if algo == "sac":
        return SAC(ent_coef="auto", **common)
    if algo == "ddpg":
        n = env.action_space.shape[0]
        noise = NormalActionNoise(np.zeros(n), t.ddpg_noise_sigma * np.ones(n))
        return DDPG(action_noise=noise, **common)
    raise ValueError(f"Unknown algorithm {algo!r}; choose from {ALGOS}")


def _policy_strategy(predict_fn: Callable[[np.ndarray], np.ndarray], cfg: Config, name: str):
    return PolicyStrategy(predict_fn, cfg.features.lookback, cfg.env.action_scale, name=name)


def make_validation_callback(data: MarketData, cfg: Config, save_dir: Path, algo: str):
    """Callback that backtests on the validation split and keeps the best model by net Sharpe."""
    from stable_baselines3.common.callbacks import BaseCallback

    class ValidationCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self.best = -np.inf
            self.history: list[dict[str, float]] = []

        def _evaluate(self) -> None:
            strategy = _policy_strategy(
                lambda obs: self.model.predict(obs, deterministic=True)[0], cfg, algo
            )
            metrics = summarize(run_backtest(strategy, data, cfg, split="val"), data)
            self.history.append({"timesteps": self.num_timesteps, **metrics})
            log.info(
                "[%s] step %d  val net Sharpe %.3f  turnover %.3f",
                algo, self.num_timesteps, metrics["net_sharpe"], metrics["avg_turnover"],
            )
            if metrics["net_sharpe"] > self.best:
                self.best = metrics["net_sharpe"]
                self.model.save(save_dir / "best_model")

        def _on_step(self) -> bool:
            if self.n_calls % cfg.train.eval_freq == 0:
                self._evaluate()
            return True

        def _on_training_end(self) -> None:
            self._evaluate()

    return ValidationCallback()


def train_agent(
    algo: str, data: MarketData, cfg: Config, seed: int, out_dir: Path
) -> dict[str, Any]:
    """Train one agent and write ``best_model.zip``, ``final_model.zip`` and ``summary.json``."""
    from .env import PortfolioEnv  # lazy: needs gymnasium

    out_dir.mkdir(parents=True, exist_ok=True)
    env = PortfolioEnv(data, cfg, split="train", random_start=True)
    model = build_model(algo, env, cfg, seed)
    callback = make_validation_callback(data, cfg, out_dir, algo)

    log.info("Training %s (seed %d) for %d steps", algo, seed, cfg.train.total_timesteps)
    model.learn(total_timesteps=cfg.train.total_timesteps, callback=callback)
    model.save(out_dir / "final_model")
    if not (out_dir / "best_model.zip").exists():
        model.save(out_dir / "best_model")

    pd.DataFrame(callback.history).to_csv(out_dir / "val_history.csv", index=False)
    summary = {
        "algo": algo,
        "seed": seed,
        "best_val_sharpe": float(callback.best),
        "timesteps": cfg.train.total_timesteps,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_policy(algo: str, model_dir: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Load ``best_model.zip`` and return a deterministic ``obs -> raw action`` function."""
    from stable_baselines3 import DDPG, SAC

    cls = {"sac": SAC, "ddpg": DDPG}[algo]
    model = cls.load(model_dir / "best_model", device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]
