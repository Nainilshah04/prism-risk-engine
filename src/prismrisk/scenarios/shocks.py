"""Hypothetical macro shock and fixed-income duration/convexity stress models.

Implements FR-S2 and FR-S3:
- Bond price approximation: dP/P = -D * dy + 0.5 * C * (dy)^2
- Factor-to-asset sensitivity mapping for equity, gold, FX, and rates shocks.
"""

from typing import Dict, List

import pandas as pd

from prismrisk.config import AssetConfig, HypotheticalScenarioConfig
from prismrisk.models import ScenarioResult
from prismrisk.utils.validation import validate_weights


def bond_price_shock(
    rates_bp: float,
    duration: float,
    convexity: float = 0.0,
) -> float:
    """Estimate fixed-income relative price change via modified duration and convexity.

    Formula:
        dy = rates_bp / 10_000
        dP / P = -duration * dy + 0.5 * convexity * (dy ** 2)

    Args:
        rates_bp: Parallel yield shift in basis points (e.g. +100.0 for +1%).
        duration: Modified duration in years (non-negative).
        convexity: Convexity parameter (default: 0.0).

    Returns:
        Relative price return fraction (negative for yield increase when duration > 0).
    """
    if duration < 0:
        raise ValueError(f"Duration must be non-negative, got {duration}")
    dy = rates_bp / 10000.0
    return float(-duration * dy + 0.5 * convexity * (dy**2))


def _compute_asset_shock(
    asset_name: str,
    asset_cfg: AssetConfig,
    shocks: Dict[str, float],
) -> float:
    """Compute shocked return for a single asset given a macro factor shock dict."""
    total_impact = 0.0

    for factor, shock_val in shocks.items():
        if factor == "rates_bp":
            if asset_cfg.type == "debt" or asset_cfg.duration is not None:
                dur = asset_cfg.duration if asset_cfg.duration is not None else 0.0
                conv = asset_cfg.convexity if asset_cfg.convexity is not None else 0.0
                total_impact += bond_price_shock(
                    rates_bp=shock_val,
                    duration=dur,
                    convexity=conv,
                )
            elif "rates_bp" in asset_cfg.sensitivity:
                total_impact += asset_cfg.sensitivity["rates_bp"] * (shock_val / 10000.0)
        elif factor == asset_name or factor == asset_cfg.type:
            beta_key = f"{factor}_beta"
            beta_val = asset_cfg.sensitivity.get(beta_key, 1.0)
            total_impact += shock_val * beta_val
        elif factor in asset_cfg.sensitivity:
            total_impact += asset_cfg.sensitivity[factor] * shock_val
        elif f"{factor}_beta" in asset_cfg.sensitivity:
            total_impact += asset_cfg.sensitivity[f"{factor}_beta"] * shock_val

    return float(total_impact)


def apply_hypothetical_shock(
    name: str,
    shocks: Dict[str, float],
    assets_config: Dict[str, AssetConfig],
    weights: pd.Series,
) -> ScenarioResult:
    """Apply hypothetical factor shocks across portfolio assets.

    Args:
        name: Descriptive scenario label.
        shocks: Mapping of factor names (e.g. 'equity', 'rates_bp', 'fx_inr') to shock magnitude.
        assets_config: Asset metadata dictionary containing type, sensitivity, duration, convexity.
        weights: Portfolio weights Series summing to 1.0.

    Returns:
        ScenarioResult with category='hypothetical', per-asset shocked returns,
        and weighted portfolio impact.
    """
    assets = list(weights.index)
    validate_weights(weights, expected_assets=assets)

    missing_cfg = [a for a in assets if a not in assets_config]
    if missing_cfg:
        raise ValueError(f"Assets missing from assets_config: {missing_cfg}")

    asset_impacts: Dict[str, float] = {}
    for asset in assets:
        asset_impacts[asset] = _compute_asset_shock(
            asset_name=asset,
            asset_cfg=assets_config[asset],
            shocks=shocks,
        )

    impact_series = pd.Series(asset_impacts, dtype=float)
    portfolio_impact = float(impact_series.loc[assets].dot(weights.loc[assets]))

    return ScenarioResult(
        name=name,
        asset_returns=impact_series,
        portfolio_impact=portfolio_impact,
        category="hypothetical",
        details={"shocks": dict(shocks)},
    )


def run_hypothetical_scenarios(
    scenarios: List[HypotheticalScenarioConfig],
    assets_config: Dict[str, AssetConfig],
    weights: pd.Series,
) -> List[ScenarioResult]:
    """Run all configured hypothetical stress tests."""
    return [
        apply_hypothetical_shock(
            name=sc.name,
            shocks=sc.shocks,
            assets_config=assets_config,
            weights=weights,
        )
        for sc in scenarios
    ]


def scenarios_to_dataframe(results: List[ScenarioResult]) -> pd.DataFrame:
    """Convert a list of ScenarioResult objects into a clean summary DataFrame.

    Returns:
        DataFrame indexed by scenario name with Category, Portfolio Impact,
        and per-asset return columns.
    """
    if not results:
        return pd.DataFrame(columns=["Category", "Portfolio Impact"])

    rows: List[Dict[str, object]] = []
    for res in results:
        row: Dict[str, object] = {
            "Scenario": res.name,
            "Category": res.category.capitalize(),
            "Portfolio Impact": res.portfolio_impact,
        }
        for asset, val in res.asset_returns.items():
            row[str(asset)] = float(val)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Scenario")
    return df
