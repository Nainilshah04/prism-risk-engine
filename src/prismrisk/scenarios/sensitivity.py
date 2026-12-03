"""Two-dimensional multi-factor sensitivity grid analysis (FR-S4)."""

from typing import Dict, List

import pandas as pd

from prismrisk.config import AssetConfig
from prismrisk.scenarios.shocks import apply_hypothetical_shock
from prismrisk.utils.validation import validate_weights


def compute_sensitivity_grid(
    x_factor: str,
    x_values: List[float],
    y_factor: str,
    y_values: List[float],
    assets_config: Dict[str, AssetConfig],
    weights: pd.Series,
) -> pd.DataFrame:
    """Compute a 2D portfolio impact grid across two simultaneous factor shocks.

    Args:
        x_factor: Column factor name (e.g. 'equity').
        x_values: Shock values along columns.
        y_factor: Row factor name (e.g. 'rates_bp').
        y_values: Shock values along rows.
        assets_config: Asset metadata dictionary.
        weights: Portfolio weights Series summing to 1.0.

    Returns:
        DataFrame with index=y_values (named y_factor) and columns=x_values
        (named x_factor), containing portfolio impact fractions.
    """
    if not x_values or not y_values:
        raise ValueError("Sensitivity grid x_values and y_values cannot be empty.")

    validate_weights(weights, expected_assets=list(weights.index))

    matrix: List[List[float]] = []
    for y_val in y_values:
        row_vals: List[float] = []
        for x_val in x_values:
            shocks = {x_factor: float(x_val), y_factor: float(y_val)}
            res = apply_hypothetical_shock(
                name=f"{x_factor}={x_val}, {y_factor}={y_val}",
                shocks=shocks,
                assets_config=assets_config,
                weights=weights,
            )
            row_vals.append(res.portfolio_impact)
        matrix.append(row_vals)

    grid_df = pd.DataFrame(
        matrix,
        index=pd.Index(y_values, name=y_factor),
        columns=pd.Index(x_values, name=x_factor),
    )
    return grid_df
