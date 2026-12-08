"""Environment tests; skipped automatically when gymnasium is not installed."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from rlpf.env import PortfolioEnv  # noqa: E402


def test_spaces_and_reset(data, cfg):
    env = PortfolioEnv(data, cfg, split="train", random_start=True)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert info["portfolio_value"] == 1.0
    assert env.action_space.shape == (data.n_assets + 1,)


def test_episode_runs_to_truncation_with_valid_weights(data, cfg):
    env = PortfolioEnv(data, cfg, split="val", random_start=False)
    env.reset(seed=0)
    steps, truncated = 0, False
    while not truncated:
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and not terminated
        assert info["cost"] >= 0
        steps += 1
    assert steps == env._end - 1 - env._first


def test_env_matches_backtester(data, cfg):
    """The training environment and the backtester must produce identical net returns."""
    from rlpf.backtest import run_backtest
    from rlpf.strategies import PolicyStrategy

    rng = np.random.default_rng(3)
    actions = rng.uniform(-1, 1, size=(10_000, data.n_assets + 1)).astype(np.float32)
    cursor = iter(range(10_000))

    class Replay(PolicyStrategy):
        def act(self, t, weights, d):
            from rlpf.simulator import softmax_weights

            return softmax_weights(actions[next(cursor)], cfg.env.action_scale)

    res = run_backtest(Replay(lambda o: o, cfg.features.lookback, 4.0), data, cfg, "val")

    env = PortfolioEnv(data, cfg, split="val", random_start=False)
    env.reset(seed=0)
    net = []
    for i in range(len(res.net_returns)):
        _, _, _, _, info = env.step(actions[i])
        net.append(np.expm1(info["net_log_return"]))
    np.testing.assert_allclose(net, res.net_returns, atol=1e-10)


def test_gymnasium_env_checker(data, cfg):
    from gymnasium.utils.env_checker import check_env

    check_env(PortfolioEnv(data, cfg, split="train", random_start=True))
