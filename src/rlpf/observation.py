"""Observation construction shared by the training environment and the backtester."""

from __future__ import annotations

import numpy as np


def observation_size(lookback: int, n_assets: int, n_features: int) -> int:
    return lookback * n_assets * n_features + (n_assets + 1)


def build_observation(
    features: np.ndarray, t: int, lookback: int, weights: np.ndarray
) -> np.ndarray:
    """Flattened lookback window of features ending at ``t`` plus current weights.

    ``weights`` includes the cash weight (last entry), which doubles as the available cash.
    """
    if t < lookback - 1:
        raise IndexError(f"Index {t} has fewer than {lookback} rows of history")
    window = features[t - lookback + 1 : t + 1]
    return np.concatenate([window.ravel(), weights]).astype(np.float32)
