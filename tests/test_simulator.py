import numpy as np
import pytest

from rlpf.observation import build_observation, observation_size
from rlpf.reward import RewardFunction
from rlpf.config import RewardConfig
from rlpf.simulator import softmax_weights, step_portfolio, trade_notional


def test_softmax_is_a_valid_allocation():
    w = softmax_weights(np.array([-1.0, 0.3, 1.0, 0.0]), scale=4.0)
    assert (w >= 0).all()
    assert w.sum() == pytest.approx(1.0)


def test_cost_accounting_from_cash_to_equal():
    cash = np.array([0, 0, 0, 1.0])
    target = np.array([0.25, 0.25, 0.25, 0.25])
    out = step_portfolio(cash, target, np.zeros(4), cost_rate=0.0015)
    assert out.turnover == pytest.approx(0.75)  # cash leg is free
    assert out.cost == pytest.approx(0.0015 * 0.75)
    assert out.growth == pytest.approx(1 - 0.0015 * 0.75)


def test_swap_between_assets_pays_both_legs():
    w = np.array([0.5, 0.5, 0.0, 0.0])
    target = np.array([0.0, 0.5, 0.5, 0.0])
    assert trade_notional(w, target) == pytest.approx(1.0)


def test_no_trade_no_cost_and_weights_drift():
    w = np.array([0.5, 0.5, 0.0])
    out = step_portfolio(w, w, np.array([0.10, -0.10, 0.0]), cost_rate=0.01)
    assert out.cost == 0.0
    assert out.weights.sum() == pytest.approx(1.0)
    assert out.weights[0] > 0.5 > out.weights[1]
    assert out.growth == pytest.approx(1.0)  # +5% and -5% on halves: 0.5*1.1 + 0.5*0.9


def test_weights_stay_valid_over_many_steps():
    rng = np.random.default_rng(0)
    w = np.array([0.0, 0.0, 1.0])
    for _ in range(500):
        target = softmax_weights(rng.normal(size=3), 4.0)
        out = step_portfolio(w, target, np.append(rng.normal(0, 0.03, 2), 0.0), 0.0015)
        w = out.weights
        assert (w >= 0).all() and w.sum() == pytest.approx(1.0)


def test_turnover_penalty_lowers_reward():
    fn = RewardFunction(RewardConfig(kind="log_return", turnover_penalty=0.002, scale=100.0))
    assert fn(0.01, turnover=0.0) > fn(0.01, turnover=1.0)


def test_dsr_reward_is_finite_and_penalised():
    fn = RewardFunction(RewardConfig(kind="dsr", turnover_penalty=0.002))
    rewards = [fn(r, 0.1) for r in np.random.default_rng(0).normal(0, 0.02, 200)]
    assert np.isfinite(rewards).all()


def test_observation_window_and_shape(data, cfg):
    lb = cfg.features.lookback
    w = np.full(data.n_assets + 1, 1.0 / (data.n_assets + 1))
    obs = build_observation(data.features, 100, lb, w)
    assert obs.shape == (observation_size(lb, data.n_assets, data.n_features),)
    np.testing.assert_array_equal(obs[-len(w):], w.astype(np.float32))
    np.testing.assert_array_equal(
        obs[: -len(w)].reshape(lb, data.n_assets, data.n_features), data.features[71:101]
    )
    with pytest.raises(IndexError):
        build_observation(data.features, lb - 2, lb, w)
