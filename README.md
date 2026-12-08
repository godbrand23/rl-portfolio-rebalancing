# Autonomous Portfolio Rebalancing under Transaction Costs

A reinforcement-learning agent (SAC, with DDPG as a baseline) that learns **when and how much to
rebalance** a portfolio of crypto and growth equities, with fees and slippage built directly into
the learning objective. It is compared against Equal Weight, Buy & Hold and Markowitz
Mean-Variance using **Net Sharpe ratio** and a **transaction-fee sensitivity** study.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -e ".[dev]"                                # or: pip install -r requirements.txt
pytest                                                 # 22 tests, ~1 s
```

On Google Colab: upload the folder, `pip install -r requirements.txt`, then
`pip install -e . --no-deps`.

## Run the experiment

All commands read `configs/default.yaml`; override any value with `--set section.key=value`.

```bash
# 0. Check data and splits (downloads from yfinance once, then cached in data/raw)
python -m rlpf prepare

# 1. Train SAC and DDPG, 3 seeds each (best model per seed chosen on VALIDATION net Sharpe)
python -m rlpf train

# 2. Backtest agents + baselines on the held-out test period
python -m rlpf evaluate

# 3. Fee sensitivity (agents trained once; add --retrain to retrain at every fee, slow)
python -m rlpf fee-sensitivity
python -m rlpf fee-sensitivity --retrain --fees 0 10 50

# 4. Optional: random-search SAC hyperparameters on validation Sharpe
python -m rlpf tune --trials 10
```

Quick pipeline check without internet or long training (results are meaningless):

```bash
python -m rlpf train --config configs/smoke.yaml
python -m rlpf evaluate --config configs/smoke.yaml
```

Outputs land in `runs/default/`: `models/`, `results/metrics_test.{csv,md}`,
`results/equity_curves.png`, `results/net_sharpe.png`, `results/weights_sac.png`,
`results/fee_sensitivity.{csv,png}`.

## How it works

| Piece | Where | Design |
|---|---|---|
| Data | `data.py`, `features.py` | yfinance adjusted closes aligned to common trading days. Features per asset: log return, RSI, MACD histogram / price, rolling volatility. All causal. Normalised with **train-only** statistics, clipped to ±5. |
| Splits | `config.py` | Chronological: train to 2022-12-31, validation to 2024-06-30, test after. |
| State | `observation.py` | 30-day lookback window of features, plus current weights including the cash weight. |
| Action | `simulator.py` | Raw vector in [-1, 1], softmax with temperature → non-negative weights summing to one (no leverage, no shorting). |
| Costs | `simulator.py` | `(fee + slippage) × traded notional` on risky legs; cash is free. Episodes start fully in cash, so entry costs count. |
| Reward | `reward.py` | Net log return (already after costs) minus `turnover_penalty × turnover`. Optional differential Sharpe ratio (`reward.kind: dsr`). |
| Agents | `agents.py` | Stable-Baselines3 SAC (auto entropy) and DDPG (Gaussian noise). Random 252-day training windows. Best checkpoint by validation net Sharpe. |
| Baselines | `strategies.py` | Equal Weight (monthly), Buy & Hold, rolling Markowitz (long-only, Ledoit-Wolf covariance, monthly). |
| Evaluation | `backtest.py`, `metrics.py` | One backtester for all strategies, so every method pays identical costs. |

Timing has no look-ahead: weights chosen at close *t* are traded at close *t* and earn the return
from *t* to *t+1*. A test (`test_env_matches_backtester`) checks that the training environment
and the backtester give identical returns.

## Proposal timetable → code

| Weeks | Deliverable | Command / module |
|---|---|---|
| 1-2 | Data, features, splits | `prepare`, `features.py` |
| 3-4 | Gymnasium env with configurable fees | `env.py`, `costs.*` config |
| 5-6 | DDPG baseline | `train --algos ddpg` |
| 7-8 | SAC with entropy regularisation | `train --algos sac` |
| 9-10 | Tuning, fee sensitivity, baseline backtests | `tune`, `fee-sensitivity`, `evaluate` |
| 11 | Final Net Sharpe benchmark | `results/metrics_test.md` |

## Honest limitations

- RL results are noisy and seed-dependent; report mean ± std over seeds, not the best seed.
- Costs are a simple proportional model. No market impact, borrowing costs or taxes.
- A single test period reflects one market regime; the sensitivity study trains once unless
  `--retrain` is used, so an agent trained at 10 bps is evaluated off-distribution at other fees.
- Markowitz uses sample means, which are noisy; it is a standard but weak benchmark in crypto.
- Past performance of any backtest does not predict future returns. This is a course project,
  not investment advice.
