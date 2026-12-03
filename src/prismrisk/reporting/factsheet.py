"""Self-contained HTML risk factsheet generator (FR-U1)."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Environment, FileSystemLoader, select_autoescape

from prismrisk.models import Results
from prismrisk.reporting.charts import generate_factsheet_charts

TEMPLATE_DIR = Path(__file__).parent / "templates"


def _build_template_context(results: Results, charts: Dict[str, str]) -> Dict[str, Any]:
    """Transform a Results object into template-ready context dictionaries."""
    cfg = results.config
    port_row = results.metrics_table.loc["Portfolio"]

    allocation_str = " / ".join(
        f"{k.capitalize()} {v:.0%}" for k, v in cfg.portfolio.weights.items()
    )

    has_benchmark = "Beta" in results.metrics_table.columns
    metrics_rows: List[Dict[str, Any]] = []
    for name, row in results.metrics_table.iterrows():
        metrics_rows.append(
            {
                "name": str(name),
                "cagr": float(row["CAGR"]),
                "vol": float(row["Annual Vol"]),
                "sharpe": float(row["Sharpe"]),
                "sortino": float(row["Sortino"]),
                "mdd": float(row["Max Drawdown"]),
                "calmar": float(row["Calmar"]),
                "beta": float(row.get("Beta", 0.0)),
                "te": float(row.get("Tracking Error", 0.0)),
                "ir": float(row.get("Info Ratio", 0.0)),
            }
        )

    var_rows: List[Dict[str, Any]] = []
    for conf, row in results.var_table.iterrows():
        var_rows.append(
            {
                "confidence": str(conf),
                "h_var": float(row["Historical VaR"]),
                "h_cvar": float(row["Historical CVaR"]),
                "p_var": float(row["Parametric VaR"]),
                "p_cvar": float(row["Parametric CVaR"]),
                "mc_var": float(row.get("Monte Carlo VaR", 0.0)),
                "mc_cvar": float(row.get("Monte Carlo CVaR", 0.0)),
                "fhs_var": float(row.get("FHS (GARCH) VaR", 0.0)),
                "fhs_cvar": float(row.get("FHS (GARCH) CVaR", 0.0)),
            }
        )

    kupiec_rows: List[Dict[str, Any]] = []
    for (model, conf), row in results.var_backtest.iterrows():
        kupiec_rows.append(
            {
                "model": str(model),
                "confidence": str(conf),
                "observed": int(row["Observed Breaches"]),
                "expected": row["Expected Breaches"],
                "rate": str(row["Breach Rate"]),
                "exp_rate": str(row["Expected Rate"]),
                "lr": float(row["LR Stat"]),
                "p_val": float(row["p-value"]),
                "decision": str(row["Kupiec Decision"]),
                "ind_p": float(row.get("Ind p-value", 1.0)),
                "cc_decision": str(row.get("CC Decision", "PASS")),
            }
        )

    strategy_rows: List[Dict[str, Any]] = []
    for strat, row in results.strategy_table.iterrows():
        strategy_rows.append(
            {
                "strategy": str(strat),
                "cagr": str(row["CAGR"]),
                "vol": str(row["Annual Vol"]),
                "sharpe": str(row["Sharpe"]),
                "mdd": str(row["Max Drawdown"]),
                "calmar": str(row["Calmar"]),
                "turnover": str(row["Annual Turnover"]),
                "costs": str(row["Total Costs (bps)"]),
            }
        )

    scenario_rows: List[Dict[str, Any]] = []
    for name, row in results.scenario_table.iterrows():
        scenario_rows.append(
            {
                "name": str(name),
                "category": str(row["Category"]),
                "impact": float(row["Portfolio Impact"]),
            }
        )

    return {
        "project": cfg.project,
        "sample_start": results.dq_report.effective_start.strftime("%Y-%m-%d"),
        "sample_end": results.dq_report.effective_end.strftime("%Y-%m-%d"),
        "trading_days": results.dq_report.total_trading_days,
        "trading_days_yr": cfg.metrics.trading_days,
        "allocation_str": allocation_str,
        "rebalance": cfg.portfolio.rebalance,
        "rf_pct": f"{cfg.risk_free.annual_rate:.2%}",
        "max_ffill": cfg.data.max_ffill_days,
        "dq_passed": results.dq_report.passed_checks,
        "port_cagr": float(port_row["CAGR"]),
        "port_vol": float(port_row["Annual Vol"]),
        "port_sharpe": float(port_row["Sharpe"]),
        "port_mdd": float(port_row["Max Drawdown"]),
        "port_calmar": float(port_row["Calmar"]),
        "has_benchmark": has_benchmark,
        "metrics_rows": metrics_rows,
        "var_rows": var_rows,
        "kupiec_rows": kupiec_rows,
        "strategy_rows": strategy_rows,
        "scenario_rows": scenario_rows,
        "strat_lookback": cfg.strategies.lookback,
        "strat_cost_bps": cfg.strategies.cost_bps,
        "strat_cov": cfg.strategies.covariance,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "charts": charts,
    }


def generate_factsheet(results: Results, output_path: str | Path) -> Path:
    """Render a self-contained HTML risk factsheet with embedded base64 charts.

    Args:
        results: Completed Results container from `pipeline.run_analysis`.
        output_path: Destination HTML file path.

    Returns:
        Resolved Path to the generated HTML file.
    """
    charts = generate_factsheet_charts(results)
    context = _build_template_context(results, charts)

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    template = env.get_template("factsheet.html.j2")
    html = template.render(**context)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
