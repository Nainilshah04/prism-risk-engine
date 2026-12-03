"""Unified analytical orchestration pipeline for Prism Risk Engine.

Enforces architecture rule: CLI, HTML Factsheet, and Streamlit dashboard all
consume `run_analysis(config) -> Results` without duplicating analytics logic.
"""

from pathlib import Path
from typing import Dict, List, Optional, cast

import pandas as pd

from prismrisk.config import Config
from prismrisk.data.cache import ParquetCache
from prismrisk.data.calendar import align_prices
from prismrisk.data.providers import DataProvider, SnapshotProvider, YFinanceProvider
from prismrisk.data.quality import generate_quality_report
from prismrisk.metrics.correlation import correlation_matrix
from prismrisk.metrics.drawdown import calmar_ratio, drawdown_series, max_drawdown
from prismrisk.metrics.ratios import (
    beta,
    information_ratio,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
)
from prismrisk.metrics.returns import cagr, portfolio_returns, simple_returns
from prismrisk.metrics.volatility import annualised_vol, ewma_vol, rolling_vol
from prismrisk.models import KupiecResult, Results, ScenarioResult
from prismrisk.portfolio.backtest import compare_strategies
from prismrisk.portfolio.contribution import risk_contributions
from prismrisk.portfolio.covariance import estimate_cov
from prismrisk.risk.backtest import backtest_var_model, rolling_var
from prismrisk.risk.garch import filtered_historical_simulation_var, fit_garch11
from prismrisk.risk.var import compare_var_models
from prismrisk.scenarios.historical import replay_historical_scenario
from prismrisk.scenarios.sensitivity import compute_sensitivity_grid
from prismrisk.scenarios.shocks import run_hypothetical_scenarios, scenarios_to_dataframe


def _build_metrics_table(
    port_rets: pd.Series,
    asset_rets: pd.DataFrame,
    benchmark_rets: Optional[pd.Series],
    rf_annual: float,
    trading_days: int,
) -> pd.DataFrame:
    """Compute core fund and risk metrics table for Portfolio, Assets, and Benchmark."""
    series_map: Dict[str, pd.Series] = {"Portfolio": port_rets}
    for col in asset_rets.columns:
        series_map[str(col)] = asset_rets[col]
    if benchmark_rets is not None:
        series_map["Benchmark"] = benchmark_rets

    rows: List[Dict[str, object]] = []
    for name, s in series_map.items():
        dd = max_drawdown(s)
        row: Dict[str, object] = {
            "Series": name,
            "CAGR": cagr(s, trading_days=trading_days),
            "Annual Vol": annualised_vol(s, trading_days=trading_days),
            "Sharpe": sharpe_ratio(s, rf_annual=rf_annual, trading_days=trading_days),
            "Sortino": sortino_ratio(s, rf_annual=rf_annual, trading_days=trading_days),
            "Max Drawdown": dd.depth,
            "Calmar": calmar_ratio(s, trading_days=trading_days),
        }
        if benchmark_rets is not None and name != "Benchmark":
            row["Beta"] = beta(s, benchmark_rets)
            row["Tracking Error"] = tracking_error(s, benchmark_rets, trading_days=trading_days)
            row["Info Ratio"] = information_ratio(s, benchmark_rets, trading_days=trading_days)
        elif benchmark_rets is not None:
            row["Beta"] = 1.0
            row["Tracking Error"] = 0.0
            row["Info Ratio"] = 0.0
        rows.append(row)

    return pd.DataFrame(rows).set_index("Series")


def run_analysis(
    config: Config,
    offline: bool = True,
    refresh: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Results:
    """Execute the end-to-end Prism Risk Engine analytical workflow.

    Args:
        config: Validated Config object.
        offline: If True, load committed Parquet snapshot instead of live provider.
        refresh: If True (and offline=False), force re-download from yfinance.
        start_date: Optional override for sample start date (YYYY-MM-DD).
        end_date: Optional override for sample end date (YYYY-MM-DD).

    Returns:
        Results dataclass bundling all computed tables, series, and diagnostics.
    """
    eff_start = start_date if start_date is not None else config.data.start
    eff_end = end_date if end_date is not None else config.data.end
    tickers = {name: asset.ticker for name, asset in config.assets.items()}

    provider: DataProvider
    if offline:
        snapshot_path = Path(config.data.snapshot_dir) / "market_data_snapshot.parquet"
        provider = SnapshotProvider(snapshot_path)
        raw_prices = provider.fetch_all(tickers=tickers, start=eff_start, end=eff_end)
    else:
        cache = ParquetCache(
            cache_dir=config.data.cache_dir,
            snapshot_dir=config.data.snapshot_dir,
        )
        provider = YFinanceProvider()
        raw_prices = cache.load_or_fetch(
            tickers=tickers,
            provider=provider,
            refresh=refresh,
            start=eff_start,
            end=eff_end,
        )

    portfolio_assets = list(config.portfolio.weights.keys())
    aligned_prices, start_dates = align_prices(
        raw_prices=raw_prices,
        max_ffill_days=config.data.max_ffill_days,
        start_date=eff_start,
        end_date=eff_end,
        anchor_columns=portfolio_assets,
    )
    dq_report = generate_quality_report(
        aligned_prices=aligned_prices,
        raw_prices=raw_prices.reindex(aligned_prices.index),
        asset_start_dates=start_dates,
    )

    all_rets = cast(pd.DataFrame, simple_returns(aligned_prices))
    weights = pd.Series(config.portfolio.weights, dtype=float)
    asset_rets = all_rets[portfolio_assets]

    port_rets = portfolio_returns(asset_rets, weights)
    bench_rets: Optional[pd.Series] = (
        all_rets["benchmark"] if "benchmark" in all_rets.columns else None
    )

    td = config.metrics.trading_days
    rf = config.risk_free.annual_rate

    metrics_table = _build_metrics_table(
        port_rets=port_rets,
        asset_rets=asset_rets,
        benchmark_rets=bench_rets,
        rf_annual=rf,
        trading_days=td,
    )

    dd_series = drawdown_series(port_rets)
    dd_stats = max_drawdown(port_rets)

    rolling_vols = {
        w: rolling_vol(port_rets, window=w, trading_days=td)
        for w in config.metrics.vol_windows
        if len(port_rets) >= w
    }
    ewma_series = ewma_vol(port_rets, lam=config.metrics.ewma_lambda, trading_days=td)
    corr_mat = correlation_matrix(asset_rets)

    cov_mat = estimate_cov(asset_rets, method=config.strategies.covariance)
    rc_df = risk_contributions(weights, cov_mat)

    var_table = compare_var_models(
        returns=port_rets,
        mu=asset_rets.mean(),
        cov=asset_rets.cov(),
        weights=weights,
        confidences=config.risk.confidence,
        n_paths=config.risk.mc_paths,
        seed=config.risk.seed,
    )

    garch_fit = fit_garch11(port_rets, trading_days=td) if len(port_rets) >= 60 else None
    if garch_fit is not None:
        fhs_vars = []
        fhs_cvars = []
        for conf in sorted(config.risk.confidence):
            fhs_res = filtered_historical_simulation_var(
                port_rets,
                confidence=conf,
                trading_days=td,
            )
            fhs_vars.append(fhs_res.var)
            fhs_cvars.append(fhs_res.cvar)
        var_table["FHS (GARCH) VaR"] = fhs_vars
        var_table["FHS (GARCH) CVaR"] = fhs_cvars

    var_window = min(config.risk.var_window, max(30, len(port_rets) - 1))
    var_bt_df, kupiec_by_model = backtest_var_model(
        port_rets,
        window=var_window,
        confidences=config.risk.confidence,
        methods=["historical", "parametric"],
    )

    primary_conf = max(config.risk.confidence)
    roll_hist = rolling_var(port_rets, window=var_window, confidence=primary_conf, method="historical")
    roll_param = rolling_var(port_rets, window=var_window, confidence=primary_conf, method="parametric")

    kupiec_by_conf: Dict[float, KupiecResult] = {}
    for conf in config.risk.confidence:
        key = f"historical_{int(conf * 100)}"
        if key in kupiec_by_model:
            kupiec_by_conf[conf] = kupiec_by_model[key]

    lookback = min(config.strategies.lookback, max(21, len(asset_rets) - 1))
    strategy_table, strategy_results = compare_strategies(
        returns=asset_rets,
        strategies=config.strategies.include,
        lookback=lookback,
        rebalance=config.strategies.rebalance,
        cost_bps=config.strategies.cost_bps,
        covariance_method=config.strategies.covariance,
        max_weight=config.strategies.caps.max_weight,
        min_weight=config.strategies.caps.min_weight,
        rf_annual=rf,
        trading_days=td,
    )

    sc_cfg = config.load_scenarios()
    scenario_results: List[ScenarioResult] = []
    for h_sc in sc_cfg.historical:
        start_ts = pd.Timestamp(h_sc.start)
        end_ts = pd.Timestamp(h_sc.end)
        if not asset_rets.loc[start_ts:end_ts].empty:
            scenario_results.append(
                replay_historical_scenario(
                    returns=asset_rets,
                    weights=weights,
                    name=h_sc.name,
                    start=h_sc.start,
                    end=h_sc.end,
                )
            )

    scenario_results.extend(
        run_hypothetical_scenarios(
            scenarios=sc_cfg.hypothetical,
            assets_config=config.assets,
            weights=weights,
        )
    )
    scenario_table = scenarios_to_dataframe(scenario_results)

    sensitivity_grids: Dict[str, pd.DataFrame] = {}
    for grid in sc_cfg.grids:
        sensitivity_grids[grid.name] = compute_sensitivity_grid(
            x_factor=grid.x,
            x_values=grid.x_values,
            y_factor=grid.y,
            y_values=grid.y_values,
            assets_config=config.assets,
            weights=weights,
        )

    return Results(
        prices=aligned_prices,
        returns=all_rets,
        portfolio_returns=port_rets,
        benchmark_returns=bench_rets,
        metrics_table=metrics_table,
        drawdown_series=dd_series,
        drawdown_stats=dd_stats,
        var_table=var_table,
        var_backtest=var_bt_df,
        kupiec_results=kupiec_by_conf,
        strategy_table=strategy_table,
        scenario_table=scenario_table,
        risk_contributions=rc_df,
        dq_report=dq_report,
        config=config,
        strategy_results=strategy_results,
        sensitivity_grids=sensitivity_grids,
        rolling_vols=rolling_vols,
        ewma_vol_series=ewma_series,
        correlation_matrix=corr_mat,
        rolling_var_hist=roll_hist,
        rolling_var_param=roll_param,
        kupiec_by_model=kupiec_by_model,
        garch_fit=garch_fit,
    )
