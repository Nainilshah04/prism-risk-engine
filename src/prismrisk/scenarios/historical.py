"""Historical crisis replay scenarios.

Replays realized market returns over named historical stress periods
against current portfolio weights (FR-S1).
"""

from typing import List

import pandas as pd

from prismrisk.config import HistoricalScenarioConfig
from prismrisk.metrics.drawdown import drawdown_series
from prismrisk.models import ScenarioResult
from prismrisk.utils.validation import validate_returns, validate_weights


def replay_historical_scenario(
    returns: pd.DataFrame,
    weights: pd.Series,
    name: str,
    start: str,
    end: str,
) -> ScenarioResult:
    """Replay a historical crisis window on static portfolio weights.

    Computes compounded asset returns and daily-weighted portfolio cumulative
    return over [start, end] inclusive.

    Args:
        returns: Daily simple returns DataFrame [date x asset].
        weights: Portfolio weights Series summing to 1.0.
        name: Descriptive scenario name (e.g. "COVID crash").
        start: Inclusive start date string (YYYY-MM-DD).
        end: Inclusive end date string (YYYY-MM-DD).

    Returns:
        ScenarioResult with category='historical', per-asset compounded returns,
        and aggregate portfolio impact (negative if loss).
    """
    validate_returns(returns)
    assets = list(weights.index)
    validate_weights(weights, expected_assets=assets)

    missing_cols = [a for a in assets if a not in returns.columns]
    if missing_cols:
        raise ValueError(f"Assets missing from returns DataFrame: {missing_cols}")

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts > end_ts:
        raise ValueError(f"Scenario '{name}' start ({start}) is after end ({end}).")

    window = returns[assets].loc[start_ts:end_ts]
    if window.empty:
        raise ValueError(
            f"No trading data found for historical scenario '{name}' in [{start}, {end}]."
        )

    asset_cum_returns = (1.0 + window).prod() - 1.0
    port_daily = window.dot(weights.loc[assets])
    port_cum_return = float((1.0 + port_daily).prod() - 1.0)
    dd = drawdown_series(port_daily)
    worst_dd = float(dd.min()) if not dd.empty else 0.0
    worst_day = float(port_daily.min())

    return ScenarioResult(
        name=name,
        asset_returns=asset_cum_returns,
        portfolio_impact=port_cum_return,
        category="historical",
        details={
            "start": str(window.index[0].date()),
            "end": str(window.index[-1].date()),
            "trading_days": int(len(window)),
            "max_drawdown": worst_dd,
            "worst_day": worst_day,
        },
    )


def run_historical_scenarios(
    returns: pd.DataFrame,
    weights: pd.Series,
    scenarios: List[HistoricalScenarioConfig],
) -> List[ScenarioResult]:
    """Execute all configured historical crisis replays.

    Args:
        returns: Daily simple returns DataFrame [date x asset].
        weights: Portfolio weights Series.
        scenarios: List of HistoricalScenarioConfig objects.

    Returns:
        List of ScenarioResult objects for each configured crisis window.
    """
    results: List[ScenarioResult] = []
    for sc in scenarios:
        res = replay_historical_scenario(
            returns=returns,
            weights=weights,
            name=sc.name,
            start=sc.start,
            end=sc.end,
        )
        results.append(res)
    return results
