"""Scenario analysis, historical crisis replays, and macro stress testing.

Enforces Rule R-C1: Pure functions operating on Pandas/NumPy objects. No I/O or UI imports.
"""

from prismrisk.scenarios.historical import (
    replay_historical_scenario,
    run_historical_scenarios,
)
from prismrisk.scenarios.sensitivity import compute_sensitivity_grid
from prismrisk.scenarios.shocks import (
    apply_hypothetical_shock,
    bond_price_shock,
    run_hypothetical_scenarios,
    scenarios_to_dataframe,
)

__all__ = [
    "replay_historical_scenario",
    "run_historical_scenarios",
    "bond_price_shock",
    "apply_hypothetical_shock",
    "run_hypothetical_scenarios",
    "scenarios_to_dataframe",
    "compute_sensitivity_grid",
]
