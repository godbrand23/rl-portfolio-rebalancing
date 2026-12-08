"""Matplotlib figures for the demo and report (colour-blind-safe Okabe-Ito palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .backtest import BacktestResult  # noqa: E402

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def plot_equity(results: list[BacktestResult], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for color, res in zip(PALETTE, results, strict=False):
        ax.plot(res.dates, res.equity, label=res.name, color=color, lw=2)
    ax.set(title=title, ylabel="Portfolio value (start = 1)")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weights(result: BacktestResult, tickers: tuple[str, ...], path: Path) -> None:
    labels = [*tickers, "Cash"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.stackplot(result.dates, result.weights.T, labels=labels, colors=PALETTE[: len(labels)])
    ax.set(title=f"{result.name}: target weights over time", ylim=(0, 1), ylabel="Weight")
    ax.legend(loc="upper left", ncol=len(labels), frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sharpe_bars(table: pd.DataFrame, path: Path, title: str) -> None:
    """Net Sharpe per strategy; error bars show the std across seeds where available."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    err = table["net_sharpe_std"].fillna(0.0) if "net_sharpe_std" in table else None
    ax.bar(table.index, table["net_sharpe"], yerr=err, color=PALETTE[: len(table)], capsize=4)
    ax.set(title=title, ylabel="Net Sharpe ratio")
    ax.axhline(0, color="black", lw=0.8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fee_sensitivity(df: pd.DataFrame, path: Path) -> None:
    """``df`` columns: fee_bps, strategy, net_sharpe, avg_turnover (+ optional *_std)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for color, (name, grp) in zip(PALETTE, df.groupby("strategy", sort=False), strict=False):
        grp = grp.sort_values("fee_bps")
        for ax, col in zip(axes, ("net_sharpe", "avg_turnover"), strict=True):
            ax.plot(grp["fee_bps"], grp[col], marker="o", color=color, label=name, lw=2)
            std = grp.get(f"{col}_std")
            if std is not None and std.notna().any():
                ax.fill_between(
                    grp["fee_bps"], grp[col] - std, grp[col] + std, color=color, alpha=0.15
                )
    axes[0].set(title="Net Sharpe vs. transaction fee", xlabel="Fee (bps)", ylabel="Net Sharpe")
    axes[1].set(title="Turnover vs. transaction fee", xlabel="Fee (bps)", ylabel="Avg traded notional")
    axes[0].legend(frameon=False)
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_markdown(table: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in table.columns]
    header = "| Strategy | " + " | ".join(cols) + " |"
    rule = "|---|" + "---|" * len(cols)
    rows = [
        f"| {name} | " + " | ".join(f"{row[c]:.3f}" for c in cols) + " |"
        for name, row in table.iterrows()
    ]
    return "\n".join([header, rule, *rows]) + "\n"
