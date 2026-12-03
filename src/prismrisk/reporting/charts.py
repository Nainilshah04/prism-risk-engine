"""Publication-grade Matplotlib chart generators for HTML factsheets.

Follows docs/design.md color palette and formatting standards.
"""

import base64
import io
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prismrisk.metrics.returns import cumulative_returns
from prismrisk.models import Results

PALETTE: Dict[str, str] = {
    "equity": "#1f77b4",
    "gold": "#d4a017",
    "debt": "#2a9d8f",
    "benchmark": "#6c757d",
    "portfolio": "#111827",
    "loss": "#c0392b",
    "breach": "#e74c3c",
}


def fig_to_base64(fig: plt.Figure, dpi: int = 150) -> str:
    """Serialize a Matplotlib Figure to a base64-encoded PNG data string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def plot_cumulative_performance(results: Results) -> str:
    """Plot cumulative portfolio return vs benchmark and constituent assets."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    port_cum = cumulative_returns(results.portfolio_returns) * 100.0
    ax.plot(
        port_cum.index,
        port_cum.values,
        color=PALETTE["portfolio"],
        linewidth=2.2,
        label="Portfolio (Aggregate)",
        zorder=4,
    )

    if results.benchmark_returns is not None:
        bench_cum = cumulative_returns(results.benchmark_returns) * 100.0
        ax.plot(
            bench_cum.index,
            bench_cum.values,
            color=PALETTE["benchmark"],
            linestyle="--",
            linewidth=1.5,
            label="Benchmark",
            zorder=3,
        )

    for asset in results.config.portfolio.weights:
        if asset in results.returns.columns:
            a_cum = cumulative_returns(results.returns[asset]) * 100.0
            ax.plot(
                a_cum.index,
                a_cum.values,
                color=PALETTE.get(asset, "#4b5563"),
                alpha=0.65,
                linewidth=1.1,
                label=asset.capitalize(),
            )

    ax.axhline(0.0, color="#9ca3af", linewidth=0.8)
    ax.set_title("Cumulative Compound Return (%)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Return (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_drawdown_underwater(results: Results) -> str:
    """Plot underwater drawdown curve with maximum drawdown peak/trough annotated."""
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    dd_pct = results.drawdown_series * 100.0
    ax.fill_between(dd_pct.index, dd_pct.values, 0.0, color=PALETTE["loss"], alpha=0.25)
    ax.plot(dd_pct.index, dd_pct.values, color=PALETTE["loss"], linewidth=1.3, label="Drawdown (%)")

    stats = results.drawdown_stats
    ax.scatter(
        [stats.trough_date],
        [stats.depth * 100.0],
        color=PALETTE["breach"],
        s=45,
        zorder=5,
        label=f"Max DD: {stats.depth:.2%} ({stats.trough_date.strftime('%Y-%m-%d')})",
    )

    ax.set_title("Underwater Drawdown Profile (%)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_rolling_volatility(results: Results) -> str:
    """Plot rolling 30d/90d and EWMA annualized volatility series."""
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    colors = ["#1f77b4", "#2a9d8f", "#d4a017"]
    for idx, (win, series) in enumerate(sorted(results.rolling_vols.items())):
        ax.plot(
            series.index,
            series.values * 100.0,
            linewidth=1.3,
            color=colors[idx % len(colors)],
            label=f"Rolling {win}d Vol",
        )

    if results.ewma_vol_series is not None:
        ax.plot(
            results.ewma_vol_series.index,
            results.ewma_vol_series.values * 100.0,
            color=PALETTE["portfolio"],
            linestyle=":",
            linewidth=1.3,
            label=f"EWMA (λ={results.config.metrics.ewma_lambda:.2f})",
        )

    ax.set_title("Annualized Volatility Regimes (%)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Annual Vol (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_var_breaches(results: Results) -> str:
    """Plot realized returns against rolling VaR threshold and mark breaches."""
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    if results.rolling_var_hist is None or results.rolling_var_hist.empty:
        ax.text(0.5, 0.5, "Insufficient history for rolling VaR", ha="center", va="center")
        return fig_to_base64(fig)

    roll_h = results.rolling_var_hist
    sub_rets = results.portfolio_returns.loc[roll_h.index]
    conf_pct = int(max(results.config.risk.confidence) * 100)

    ax.plot(sub_rets.index, sub_rets.values * 100.0, color=PALETTE["benchmark"], alpha=0.55, linewidth=0.8, label="Daily Return")
    ax.plot(roll_h.index, -roll_h.values * 100.0, color=PALETTE["loss"], linewidth=1.4, label=f"Historical {conf_pct}% VaR")

    if results.rolling_var_param is not None:
        roll_p = results.rolling_var_param.reindex(roll_h.index)
        ax.plot(roll_p.index, -roll_p.values * 100.0, color=PALETTE["gold"], linestyle="--", linewidth=1.2, label=f"Parametric {conf_pct}% VaR")

    breaches = sub_rets[sub_rets < -roll_h]
    ax.scatter(
        breaches.index,
        breaches.values * 100.0,
        color=PALETTE["breach"],
        s=25,
        zorder=5,
        label=f"VaR Breaches ({len(breaches)})",
    )

    ax.set_title(f"1-Step-Ahead Rolling {conf_pct}% VaR & Breaches", fontweight="bold", fontsize=11)
    ax.set_ylabel("Daily Return (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_risk_contributions(results: Results) -> str:
    """Plot portfolio weight vs percentage risk contribution per asset."""
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    rc = results.risk_contributions
    assets = [str(a) for a in rc.index]
    x = np.arange(len(assets))
    width = 0.36

    ax.bar(x - width / 2, rc["Weight"] * 100.0, width, label="Capital Weight (%)", color=PALETTE["equity"])
    ax.bar(
        x + width / 2,
        rc["Percentage Risk Contribution"] * 100.0,
        width,
        label="Risk Contribution (%)",
        color=PALETTE["loss"],
    )

    ax.set_xticks(x)
    ax.set_xticklabels([a.capitalize() for a in assets])
    ax.set_ylabel("Share (%)")
    ax.set_title("Capital Weight vs. Risk Contribution", fontweight="bold", fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_sensitivity_heatmap(grid_df: pd.DataFrame, title: str) -> str:
    """Plot 2D sensitivity stress grid heatmap with loss annotations."""
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    vals = grid_df.to_numpy(dtype=float) * 100.0
    im = ax.imshow(vals, cmap="RdYlGn", aspect="auto", vmin=-25.0, vmax=5.0)

    ax.set_xticks(np.arange(len(grid_df.columns)))
    ax.set_yticks(np.arange(len(grid_df.index)))
    ax.set_xticklabels([f"{c:.0%}" if abs(float(c)) <= 1.0 else f"{c:g}" for c in grid_df.columns], fontsize=8)
    ax.set_yticklabels([f"{r:g}" for r in grid_df.index], fontsize=8)
    ax.set_xlabel(str(grid_df.columns.name or "X Factor"), fontsize=9)
    ax.set_ylabel(str(grid_df.index.name or "Y Factor"), fontsize=9)
    ax.set_title(f"Stress Grid: {title}", fontweight="bold", fontsize=10)

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.1f}%", ha="center", va="center", color="#111827", fontsize=8, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Portfolio Impact (%)")
    fig.tight_layout()
    return fig_to_base64(fig)


def generate_factsheet_charts(results: Results) -> Dict[str, str]:
    """Generate all base64-encoded PNG charts required by the HTML factsheet."""
    charts: Dict[str, str] = {
        "cumulative": plot_cumulative_performance(results),
        "drawdown": plot_drawdown_underwater(results),
        "volatility": plot_rolling_volatility(results),
        "var_breaches": plot_var_breaches(results),
        "risk_contrib": plot_risk_contributions(results),
    }
    if results.sensitivity_grids:
        first_name, first_grid = next(iter(results.sensitivity_grids.items()))
        charts["sensitivity"] = plot_sensitivity_heatmap(first_grid, title=first_name)
    return charts
