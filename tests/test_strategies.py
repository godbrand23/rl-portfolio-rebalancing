import copy

import numpy as np
import pytest

from rlpf.backtest import run_backtest, summarize
from rlpf.metrics import compute_metrics, max_drawdown
from rlpf.strategies import (
    BuyAndHold,
    EqualWeight,
    MarkowitzMeanVariance,
    PolicyStrategy,
    solve_mean_variance,
)


def _zero_cost(cfg):
    """Return a deep copy with all transaction costs removed (never mutates the fixture)."""
    free = copy.deepcopy(cfg)
    free.costs.fee_bps = 0.0
    free.costs.slippage_bps = 0.0
    return free


def test_daily_equal_weight_without_costs_matches_mean_return(data, cfg):
    cfg = _zero_cost(cfg)
    res = run_backtest(EqualWeight(rebalance_every=1), data, cfg, "test")
    first = data.first_index("test", cfg.features.lookback)
    end = data.split_bounds("test")[1]
    expected = data.asset_returns[first + 1 : end].mean(axis=1)
    np.testing.assert_allclose(res.net_returns, expected, atol=1e-12)


def test_buy_and_hold_without_costs_matches_price_ratio(data, cfg):
    cfg = _zero_cost(cfg)
    res = run_backtest(BuyAndHold(), data, cfg, "test")
    first = data.first_index("test", cfg.features.lookback)
    end = data.split_bounds("test")[1]
    expected = (data.prices[end - 1] / data.prices[first]).mean()
    assert res.equity[-1] == pytest.approx(expected, rel=1e-9)
    assert res.turnover[1:].sum() == pytest.approx(0.0, abs=1e-9)  # only the initial purchase


def test_costs_reduce_returns_and_are_charged(data, cfg):
    res = run_backtest(EqualWeight(rebalance_every=1), data, cfg, "test")
    assert (res.costs >= 0).all() and res.costs.sum() > 0
    free = _zero_cost(cfg)
    free_res = run_backtest(EqualWeight(rebalance_every=1), data, free, "test")
    assert res.equity[-1] < free_res.equity[-1]


def test_more_frequent_rebalancing_trades_more(data, cfg):
    daily = run_backtest(EqualWeight(1), data, cfg, "test").turnover.sum()
    monthly = run_backtest(EqualWeight(21), data, cfg, "test").turnover.sum()
    assert daily > monthly


def test_markowitz_weights_are_valid_and_prefer_better_asset():
    mu = np.array([0.30, 0.05, 0.0])
    cov = np.diag([0.04, 0.04, 0.0])
    w = solve_mean_variance(mu, cov, risk_aversion=3.0)
    assert w is not None
    assert (w >= -1e-12).all() and w.sum() == pytest.approx(1.0)
    assert w[0] > w[1]


def test_markowitz_backtest_runs_and_stays_long_only(data, cfg):
    res = run_backtest(MarkowitzMeanVariance(126, 3.0, 21), data, cfg, "test")
    assert (res.weights >= 0).all()
    np.testing.assert_allclose(res.weights.sum(axis=1), 1.0)


def test_policy_strategy_uniform_action_gives_uniform_weights(data, cfg):
    strat = PolicyStrategy(lambda obs: np.zeros(data.n_assets + 1), cfg.features.lookback, 4.0)
    res = run_backtest(strat, data, cfg, "val")
    np.testing.assert_allclose(res.weights, 1.0 / (data.n_assets + 1))


def test_metrics_known_values():
    assert max_drawdown(np.array([0.1, -0.5])) == pytest.approx(0.5)
    r = np.array([0.01, -0.01] * 50)
    m = compute_metrics(r, np.zeros(100), np.zeros(100), 0.0, 252)
    assert m["net_sharpe"] == pytest.approx(0.0, abs=1e-9)
    gross_vs_net = compute_metrics(
        np.full(10, 0.001), np.full(10, 0.5), np.full(10, 0.001), 0.0, 252
    )
    assert gross_vs_net["cost_drag_bps_per_year"] == pytest.approx(0.001 * 252 * 1e4)


def test_summarize_keys(data, cfg):
    res = run_backtest(EqualWeight(21), data, cfg, "test")
    assert {"net_sharpe", "gross_sharpe", "max_drawdown", "avg_turnover"} <= set(
        summarize(res, data)
    )
