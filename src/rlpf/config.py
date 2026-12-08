"""Typed experiment configuration, loaded from YAML with CLI-style overrides."""

from __future__ import annotations

import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    tickers: list[str] = field(
        default_factory=lambda: ["BTC-USD", "ETH-USD", "NVDA", "TSLA", "ARKK"]
    )
    start: str = "2018-01-01"
    end: str = "2026-11-30"
    train_end: str = "2022-12-31"
    val_end: str = "2024-06-30"
    cache_dir: str = "data/raw"
    periods_per_year: int = 252
    risk_free_annual: float = 0.0
    synthetic: bool = False


@dataclass
class FeatureConfig:
    lookback: int = 30
    rsi_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_window: int = 20


@dataclass
class CostConfig:
    fee_bps: float = 10.0
    slippage_bps: float = 5.0

    @property
    def rate(self) -> float:
        """Total proportional cost per unit of traded notional."""
        return (self.fee_bps + self.slippage_bps) / 1e4


@dataclass
class RewardConfig:
    kind: str = "log_return"
    turnover_penalty: float = 0.001
    scale: float = 100.0
    dsr_eta: float = 0.01


@dataclass
class EnvConfig:
    action_scale: float = 4.0
    episode_length: int = 252


@dataclass
class TrainConfig:
    total_timesteps: int = 100_000
    eval_freq: int = 5_000
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    net_arch: list[int] = field(default_factory=lambda: [256, 256])
    ddpg_noise_sigma: float = 0.1
    device: str = "auto"


@dataclass
class BaselineConfig:
    rebalance_every: int = 21
    markowitz_window: int = 126
    markowitz_risk_aversion: float = 3.0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)

    def __post_init__(self) -> None:
        if self.features.lookback < 2:
            raise ValueError("features.lookback must be >= 2")
        if self.costs.fee_bps < 0 or self.costs.slippage_bps < 0:
            raise ValueError("transaction costs must be non-negative")
        if self.reward.kind not in {"log_return", "dsr"}:
            raise ValueError("reward.kind must be 'log_return' or 'dsr'")
        if not self.data.train_end < self.data.val_end < self.data.end:
            raise ValueError("require data.train_end < data.val_end < data.end")
        if self.features.macd_fast >= self.features.macd_slow:
            raise ValueError("features.macd_fast must be < features.macd_slow")


def _build(cls: type, raw: dict[str, Any]) -> Any:
    """Recursively build a (nested) dataclass from a plain dict, rejecting unknown keys."""
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in raw.items():
        target = hints[name]
        kwargs[name] = _build(target, value) if is_dataclass(target) else value
    return cls(**kwargs)


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides (value parsed as YAML) to a raw dict."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        dotted, value = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = raw
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    raw: dict[str, Any] = {}
    if path is not None and Path(path).exists():
        raw = yaml.safe_load(Path(path).read_text()) or {}
    raw = apply_overrides(raw, overrides or [])
    return _build(Config, raw)
