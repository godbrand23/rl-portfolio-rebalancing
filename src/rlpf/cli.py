"""Command-line interface: ``python -m rlpf <command>``.

Commands: prepare, train, evaluate, fee-sensitivity, tune.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .backtest import BacktestResult, run_backtest, summarize
from .config import Config, load_config
from .data import load_prices
from .features import MarketData, prepare_market_data
from .plots import (
    plot_equity,
    plot_fee_sensitivity,
    plot_sharpe_bars,
    plot_weights,
    to_markdown,
)
from .strategies import (
    BuyAndHold,
    EqualWeight,
    MarkowitzMeanVariance,
    PolicyStrategy,
    Strategy,
)

log = logging.getLogger("rlpf")
ALGOS = ("sac", "ddpg")
HEADLINE_COLS = ["net_sharpe", "gross_sharpe", "ann_return", "ann_vol", "max_drawdown", "avg_turnover"]


def load_data(cfg: Config) -> MarketData:
    return prepare_market_data(load_prices(cfg.data), cfg.data, cfg.features)


def make_baselines(cfg: Config) -> list[Strategy]:
    b = cfg.baselines
    return [
        EqualWeight(b.rebalance_every),
        BuyAndHold(),
        MarkowitzMeanVariance(b.markowitz_window, b.markowitz_risk_aversion, b.rebalance_every),
    ]


def _find_models(run_dir: Path, algos: tuple[str, ...] = ALGOS) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for algo in algos:
        dirs = sorted((run_dir / "models" / algo).glob("seed*/best_model.zip"))
        if dirs:
            found[algo] = [d.parent for d in dirs]
    return found


def _agent_results(
    data: MarketData, cfg: Config, models: dict[str, list[Path]], split: str = "test"
) -> dict[str, list[tuple[BacktestResult, float]]]:
    """Backtest every trained seed. Returns ``algo -> [(result, validation Sharpe), ...]``."""
    from .agents import load_policy

    out: dict[str, list[tuple[BacktestResult, float]]] = {}
    for algo, dirs in models.items():
        for model_dir in dirs:
            strategy = PolicyStrategy(
                load_policy(algo, model_dir),
                cfg.features.lookback,
                cfg.env.action_scale,
                name=algo.upper(),
            )
            summary_path = model_dir / "summary.json"
            val = (
                json.loads(summary_path.read_text()).get("best_val_sharpe", float("nan"))
                if summary_path.exists()
                else float("nan")
            )
            out.setdefault(algo, []).append((run_backtest(strategy, data, cfg, split), val))
    return out


def _representative(runs: list[tuple[BacktestResult, float]]) -> BacktestResult:
    """Seed with the best *validation* Sharpe (never selected on test)."""
    return max(runs, key=lambda r: -np.inf if np.isnan(r[1]) else r[1])[0]


def _aggregate(
    data: MarketData, baseline_results: list[BacktestResult], agents: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary table, per-seed table). Agent rows are means across seeds."""
    rows, per_seed = [], []
    for res in baseline_results:
        rows.append({"strategy": res.name, "n_seeds": 1, **summarize(res, data)})
    for algo, runs in agents.items():
        metrics = pd.DataFrame([summarize(r, data) for r, _ in runs])
        for seed_idx, (_, row) in enumerate(metrics.iterrows()):
            per_seed.append({"strategy": algo.upper(), "seed_index": seed_idx, **row.to_dict()})
        mean = metrics.mean().to_dict()
        mean["net_sharpe_std"] = float(metrics["net_sharpe"].std(ddof=1)) if len(runs) > 1 else 0.0
        rows.append({"strategy": algo.upper(), "n_seeds": len(runs), **mean})
    return pd.DataFrame(rows).set_index("strategy"), pd.DataFrame(per_seed)


# ---------------------------------------------------------------- commands


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> None:
    data = load_data(cfg)
    print(f"Assets: {', '.join(data.tickers)}")
    print(f"Rows after feature warm-up: {len(data.dates)}")
    for name, (lo, hi) in data.splits.items():
        print(f"  {name:5s} {data.dates[lo].date()} -> {data.dates[hi - 1].date()}  ({hi - lo} days)")


def cmd_train(cfg: Config, args: argparse.Namespace) -> None:
    from .agents import train_agent

    data = load_data(cfg)
    seeds = args.seeds if args.seeds else cfg.train.seeds
    for algo in args.algos:
        for seed in seeds:
            out = args.run_dir / "models" / algo / f"seed{seed}"
            summary = train_agent(algo, data, cfg, seed, out)
            print(f"{algo} seed {seed}: best validation net Sharpe {summary['best_val_sharpe']:.3f}")
    (args.run_dir / "config_used.yaml").write_text(yaml.safe_dump(_to_dict(cfg)))


def cmd_evaluate(cfg: Config, args: argparse.Namespace) -> None:
    data = load_data(cfg)
    out_dir = args.run_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_results = [run_backtest(s, data, cfg, "test") for s in make_baselines(cfg)]
    models = _find_models(args.run_dir)
    agents = _agent_results(data, cfg, models) if models else {}
    if not agents:
        log.warning("No trained agents found under %s; reporting baselines only.", args.run_dir)

    table, per_seed = _aggregate(data, baseline_results, agents)
    table.to_csv(out_dir / "metrics_test.csv")
    if not per_seed.empty:
        per_seed.to_csv(out_dir / "metrics_per_seed.csv", index=False)

    curves = [*baseline_results, *(_representative(runs) for runs in agents.values())]
    plot_equity(curves, out_dir / "equity_curves.png", "Test-period portfolio value (net of costs)")
    plot_sharpe_bars(table, out_dir / "net_sharpe.png", "Net Sharpe ratio on the test period")
    for algo, runs in agents.items():
        plot_weights(_representative(runs), data.tickers, out_dir / f"weights_{algo}.png")

    markdown = to_markdown(table, HEADLINE_COLS)
    (out_dir / "metrics_test.md").write_text(markdown)
    print(markdown)
    print(f"Saved results to {out_dir}")


def cmd_fee_sensitivity(cfg: Config, args: argparse.Namespace) -> None:
    data = load_data(cfg)
    out_dir = args.run_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for fee in args.fees:
        cfg_f = copy.deepcopy(cfg)
        cfg_f.costs.fee_bps = float(fee)
        results = [run_backtest(s, data, cfg_f, "test") for s in make_baselines(cfg_f)]
        agents: dict = {}
        if args.retrain:
            from .agents import train_agent

            fee_dir = args.run_dir / "fee_sweep" / f"fee{fee:g}"
            for algo in args.algos:
                for seed in cfg.train.seeds:
                    train_agent(algo, data, cfg_f, seed, fee_dir / "models" / algo / f"seed{seed}")
            models = _find_models(fee_dir)
        else:
            models = _find_models(args.run_dir)
        if models:
            agents = _agent_results(data, cfg_f, models)

        table, _ = _aggregate(data, results, agents)
        for name, row in table.iterrows():
            rows.append(
                {
                    "fee_bps": fee,
                    "strategy": name,
                    "net_sharpe": row["net_sharpe"],
                    "net_sharpe_std": row.get("net_sharpe_std", np.nan),
                    "avg_turnover": row["avg_turnover"],
                    "ann_return": row["ann_return"],
                }
            )
        log.info("Finished fee = %g bps", fee)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fee_sensitivity.csv", index=False)
    plot_fee_sensitivity(df, out_dir / "fee_sensitivity.png")
    print(df.pivot(index="fee_bps", columns="strategy", values="net_sharpe").round(3).to_string())
    note = "retrained at every fee" if args.retrain else "trained once at the configured fee"
    print(f"\nRL agents: {note}. Saved to {out_dir}")


def cmd_tune(cfg: Config, args: argparse.Namespace) -> None:
    """Random search for SAC on validation net Sharpe (single seed, shortened training)."""
    from .agents import train_agent

    data = load_data(cfg)
    rng = np.random.default_rng(args.seed)
    out_dir = args.run_dir / "tuning"
    records = []
    for trial in range(args.trials):
        trial_cfg = copy.deepcopy(cfg)
        params = {
            "learning_rate": float(10 ** rng.uniform(-4, -2.7)),
            "gamma": float(rng.choice([0.95, 0.97, 0.99, 0.995])),
            "batch_size": int(rng.choice([128, 256, 512])),
            "net_arch": [int(rng.choice([64, 128, 256]))] * 2,
        }
        penalty = float(10 ** rng.uniform(-4, -2.3))
        for key, value in params.items():
            setattr(trial_cfg.train, key, value)
        trial_cfg.reward.turnover_penalty = penalty
        if args.timesteps:
            trial_cfg.train.total_timesteps = args.timesteps
        summary = train_agent("sac", data, trial_cfg, args.seed, out_dir / f"trial{trial:02d}")
        records.append(
            {"trial": trial, **params, "turnover_penalty": penalty,
             "val_net_sharpe": summary["best_val_sharpe"]}
        )
        print(f"trial {trial}: val net Sharpe {summary['best_val_sharpe']:.3f}  {params}")

    df = pd.DataFrame(records).sort_values("val_net_sharpe", ascending=False)
    df.to_csv(out_dir / "tuning_results.csv", index=False)
    best = df.iloc[0].to_dict()
    suggestion = {
        "train": {k: best[k] for k in ("learning_rate", "gamma", "batch_size", "net_arch")},
        "reward": {"turnover_penalty": best["turnover_penalty"]},
    }
    (out_dir / "best_params.yaml").write_text(yaml.safe_dump(suggestion))
    print(f"\nBest trial:\n{yaml.safe_dump(suggestion)}Saved to {out_dir}")


# ---------------------------------------------------------------- entry point


def _to_dict(cfg: Config) -> dict:
    from dataclasses import asdict

    return asdict(cfg)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    common.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. costs.fee_bps=25")
    common.add_argument("--run-dir", type=Path, default=Path("runs/default"))

    parser = argparse.ArgumentParser(prog="rlpf", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", parents=[common], help="download/cache data and print splits")

    p = sub.add_parser("train", parents=[common], help="train SAC / DDPG agents")
    p.add_argument("--algos", nargs="+", choices=ALGOS, default=list(ALGOS))
    p.add_argument("--seeds", nargs="+", type=int, help="override train.seeds")

    sub.add_parser("evaluate", parents=[common], help="backtest agents and baselines on test")

    p = sub.add_parser("fee-sensitivity", parents=[common], help="sweep transaction fees")
    p.add_argument("--fees", nargs="+", type=float, default=[0, 5, 10, 25, 50, 100])
    p.add_argument("--retrain", action="store_true", help="retrain agents at every fee (slow)")
    p.add_argument("--algos", nargs="+", choices=ALGOS, default=list(ALGOS))

    p = sub.add_parser("tune", parents=[common], help="random-search SAC hyperparameters")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--timesteps", type=int, default=30_000)
    p.add_argument("--seed", type=int, default=0)
    return parser


COMMANDS = {
    "prepare": cmd_prepare,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "fee-sensitivity": cmd_fee_sensitivity,
    "tune": cmd_tune,
}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    COMMANDS[args.command](cfg, args)
    return 0
