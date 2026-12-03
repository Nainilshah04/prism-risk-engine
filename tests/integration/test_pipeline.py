"""Integration test for the full end-to-end analytical pipeline."""

from prismrisk.config import Config
from prismrisk.models import Results
from prismrisk.pipeline import run_analysis


def test_full_pipeline_offline_snapshot() -> None:
    """Verify run_analysis executes Phases 1-5 end-to-end on committed snapshot."""
    cfg = Config.load("configs/demo.yaml")
    results = run_analysis(cfg, offline=True)

    assert isinstance(results, Results)
    assert results.dq_report.passed_checks is True
    assert not results.metrics_table.empty
    assert "Portfolio" in results.metrics_table.index
    assert not results.var_table.empty
    assert not results.var_backtest.empty
    assert not results.strategy_table.empty
    assert not results.scenario_table.empty
    assert len(results.sensitivity_grids) >= 1
    assert abs(float(results.risk_contributions["Percentage Risk Contribution"].sum()) - 1.0) < 1e-6
    assert results.drawdown_stats.depth <= 0.0
