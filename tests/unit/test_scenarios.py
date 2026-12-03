"""Unit tests for Phase 5 historical replays, macro shocks, and sensitivity grids."""

import numpy as np
import pandas as pd
import pytest

from prismrisk.config import AssetConfig, HistoricalScenarioConfig, HypotheticalScenarioConfig
from prismrisk.scenarios.historical import replay_historical_scenario, run_historical_scenarios
from prismrisk.scenarios.sensitivity import compute_sensitivity_grid
from prismrisk.scenarios.shocks import (
    apply_hypothetical_shock,
    bond_price_shock,
    run_hypothetical_scenarios,
    scenarios_to_dataframe,
)


def _sample_assets_config() -> dict[str, AssetConfig]:
    return {
        "equity": AssetConfig(ticker="EQ", type="equity", sensitivity={"equity_beta": 1.0}),
        "gold": AssetConfig(ticker="GLD", type="gold", sensitivity={"gold_beta": 1.0}),
        "debt": AssetConfig(ticker="BND", type="debt", duration=5.0, convexity=25.0),
    }


def test_bond_price_shock_known_answer() -> None:
    """Verify bond duration + convexity formula against hand-computed values."""
    # dy = +100bp = 0.01; -D * dy + 0.5 * C * dy^2 = -5 * 0.01 + 0.5 * 25 * 0.0001 = -0.05 + 0.00125
    impact = bond_price_shock(rates_bp=100.0, duration=5.0, convexity=25.0)
    assert np.isclose(impact, -0.04875, atol=1e-8)

    with pytest.raises(ValueError, match="non-negative"):
        bond_price_shock(rates_bp=100.0, duration=-1.0)


def test_hypothetical_shock_and_linearity() -> None:
    """Verify factor shocks map accurately to asset weights."""
    assets_cfg = _sample_assets_config()
    weights = pd.Series({"equity": 0.60, "gold": 0.20, "debt": 0.20})

    res = apply_hypothetical_shock(
        name="Equity -20% & Rates +100bp",
        shocks={"equity": -0.20, "rates_bp": 100.0},
        assets_config=assets_cfg,
        weights=weights,
    )
    expected_debt = -5.0 * 0.01 + 0.5 * 25.0 * (0.01**2)
    expected_port = 0.60 * (-0.20) + 0.20 * 0.0 + 0.20 * expected_debt
    assert res.category == "hypothetical"
    assert np.isclose(res.asset_returns["equity"], -0.20)
    assert np.isclose(res.asset_returns["debt"], expected_debt)
    assert np.isclose(res.portfolio_impact, expected_port, atol=1e-8)


def test_hypothetical_shock_missing_asset_raises() -> None:
    """Raise explicit error when portfolio weight references unknown asset config."""
    assets_cfg = _sample_assets_config()
    weights = pd.Series({"equity": 0.5, "unknown": 0.5})
    with pytest.raises(ValueError, match="Assets missing"):
        apply_hypothetical_shock("Bad", {"equity": -0.1}, assets_cfg, weights)


def test_historical_replay_known_answer() -> None:
    """Verify historical crisis replay compounds asset returns and daily portfolio returns."""
    dates = pd.date_range("2020-02-18", periods=5, freq="B")
    rets = pd.DataFrame(
        {
            "equity": [0.01, -0.10, -0.10, 0.02, 0.01],
            "debt": [0.001, 0.002, 0.002, 0.001, 0.001],
        },
        index=dates,
    )
    weights = pd.Series({"equity": 0.5, "debt": 0.5})

    res = replay_historical_scenario(
        returns=rets,
        weights=weights,
        name="Mini Crash",
        start="2020-02-19",
        end="2020-02-21",
    )
    # 3 trading days: Feb 19, 20, 21 -> daily port rets: -0.049, -0.049, 0.0105
    expected_port = (1 - 0.049) * (1 - 0.049) * (1 + 0.0105) - 1.0
    assert res.category == "historical"
    assert res.details["trading_days"] == 3
    assert np.isclose(res.portfolio_impact, expected_port, atol=1e-8)
    assert res.details["max_drawdown"] <= 0.0


def test_historical_replay_empty_window_raises() -> None:
    """Raise ValueError when scenario dates have no overlap with returns."""
    dates = pd.date_range("2022-01-03", periods=5, freq="B")
    rets = pd.DataFrame({"equity": [0.01] * 5}, index=dates)
    weights = pd.Series({"equity": 1.0})

    with pytest.raises(ValueError, match="No trading data"):
        replay_historical_scenario(rets, weights, "Missing", "2020-02-19", "2020-03-23")


def test_sensitivity_grid_monotonicity() -> None:
    """Verify 2D sensitivity grid is monotonic along both equity and rate axes."""
    assets_cfg = _sample_assets_config()
    weights = pd.Series({"equity": 0.60, "gold": 0.20, "debt": 0.20})

    grid = compute_sensitivity_grid(
        x_factor="equity",
        x_values=[-0.30, -0.20, -0.10, 0.0],
        y_factor="rates_bp",
        y_values=[0, 50, 100, 200],
        assets_config=assets_cfg,
        weights=weights,
    )
    assert grid.shape == (4, 4)
    # Across columns (less negative equity shock -> higher impact)
    assert np.all(np.diff(grid.to_numpy(), axis=1) > 0)
    # Down rows (higher rates with positive duration -> lower impact)
    assert np.all(np.diff(grid.to_numpy(), axis=0) < 0)


def test_scenarios_runners_and_dataframe() -> None:
    """Verify batch scenario runners and summary DataFrame formatting."""
    dates = pd.date_range("2020-02-18", periods=5, freq="B")
    rets = pd.DataFrame({"equity": [-0.02] * 5, "gold": [0.01] * 5, "debt": [0.001] * 5}, index=dates)
    weights = pd.Series({"equity": 0.6, "gold": 0.2, "debt": 0.2})

    hist = run_historical_scenarios(
        rets,
        weights,
        [HistoricalScenarioConfig(name="Test Hist", start="2020-02-18", end="2020-02-24")],
    )
    hyp = run_hypothetical_scenarios(
        [HypotheticalScenarioConfig(name="Gold +10%", shocks={"gold": 0.10})],
        _sample_assets_config(),
        weights,
    )
    df = scenarios_to_dataframe(hist + hyp)
    assert len(df) == 2
    assert "Portfolio Impact" in df.columns
    assert np.isclose(float(df.loc["Gold +10%", "Portfolio Impact"]), 0.02)
