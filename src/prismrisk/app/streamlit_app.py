"""Interactive multi-page Streamlit dashboard for Prism Risk Engine (Phase 7).

Consumes `pipeline.run_analysis(config)` and `scenarios.*` pure functions
without embedding financial calculation logic in UI components.
"""

from pathlib import Path
from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from prismrisk.config import Config
from prismrisk.data.quality import format_quality_table
from prismrisk.metrics.correlation import rolling_correlation
from prismrisk.metrics.returns import cumulative_returns
from prismrisk.metrics.volatility import rolling_vol
from prismrisk.models import Results
from prismrisk.pipeline import run_analysis
from prismrisk.reporting.factsheet import generate_factsheet
from prismrisk.risk.var import historical_cvar, historical_var, parametric_var
from prismrisk.scenarios.shocks import apply_hypothetical_shock

ASSET_COLORS: Dict[str, str] = {
    "equity": "#1f77b4",
    "gold": "#d4a017",
    "debt": "#2a9d8f",
    "benchmark": "#6c757d",
    "portfolio": "#111827",
}


@st.cache_data(show_spinner="Running quantitative risk engine...")
def _cached_analysis(
    config_path: str,
    offline: bool,
    weights_tuple: tuple[tuple[str, float], ...],
    rf_rate: float,
    start_str: str,
    end_str: str,
) -> Results:
    """Load config, apply UI overrides, and execute the unified analysis pipeline."""
    cfg = Config.load(config_path)
    raw_weights = dict(weights_tuple)
    total_w = sum(raw_weights.values())
    if total_w > 0:
        cfg.portfolio.weights = {k: v / total_w for k, v in raw_weights.items()}
    cfg.risk_free.annual_rate = rf_rate
    return run_analysis(
        cfg,
        offline=offline,
        start_date=start_str,
        end_date=end_str,
    )


def main() -> None:
    """Render the Prism Risk Engine Streamlit dashboard."""
    st.set_page_config(
        page_title="Prism Risk Engine",
        page_icon="📊",
        layout="wide",
    )

    st.title("Prism Risk Engine — Multi-Asset Risk & Scenario Platform")
    st.caption(
        "Pure analytical core • Zero lookahead bias • Historical descriptive risk analytics (non-advisory)"
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("Configuration")
        config_path = st.text_input("Config YAML", value="configs/demo.yaml")
        offline = st.toggle("Offline Snapshot Mode", value=True)

        base_cfg = Config.load(config_path)
        st.subheader("Sample Window")
        default_start = pd.Timestamp(base_cfg.data.start or "2020-01-01").date()
        default_end = pd.Timestamp(base_cfg.data.end).date() if base_cfg.data.end else pd.Timestamp("2026-12-01").date()
        start_dt = st.date_input("Start Date", value=default_start)
        end_dt = st.date_input("End Date", value=default_end)

        st.subheader("Portfolio Weights (Auto-Normalized)")
        raw_w: Dict[str, float] = {}
        for asset, w_val in base_cfg.portfolio.weights.items():
            raw_w[asset] = float(
                st.slider(
                    f"{asset.capitalize()} Weight",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(w_val),
                    step=0.05,
                )
            )
        w_sum = sum(raw_w.values())
        if w_sum <= 0:
            st.error("At least one asset weight must be > 0.")
            st.stop()
        norm_w = {k: v / w_sum for k, v in raw_w.items()}
        st.caption("Normalized: " + " | ".join(f"{k}: {v:.1%}" for k, v in norm_w.items()))

        st.subheader("Risk & Volatility Parameters")
        rf_rate = float(
            st.slider(
                "Risk-Free Rate (Annual %)",
                min_value=0.0,
                max_value=12.0,
                value=float(base_cfg.risk_free.annual_rate * 100.0),
                step=0.25,
            )
        ) / 100.0
        conf_level = float(st.selectbox("Primary VaR Confidence", options=[0.95, 0.99], index=1))
        roll_window = int(st.slider("Rolling Volatility Window (Days)", min_value=20, max_value=180, value=60, step=10))

        with st.expander("Assumptions & Methodology"):
            st.markdown(
                f"""
                - **Annualization**: {base_cfg.metrics.trading_days} trading days/year
                - **Covariance**: `{base_cfg.strategies.covariance}` shrinkage
                - **Walk-Forward Rebalance**: `{base_cfg.strategies.rebalance}` ({base_cfg.strategies.cost_bps} bps tx cost)
                - **Calendar Fill Cap**: {base_cfg.data.max_ffill_days} days max forward-fill
                - **Convention**: Returns/drawdowns are negative for losses; VaR/CVaR are positive loss fractions.
                """
            )

    results = _cached_analysis(
        config_path=config_path,
        offline=offline,
        weights_tuple=tuple(sorted(norm_w.items())),
        rf_rate=rf_rate,
        start_str=str(start_dt),
        end_str=str(end_dt),
    )

    tabs = st.tabs(
        [
            "Overview",
            "Risk & Correlation",
            "VaR & Tail Risk",
            "Portfolio Strategies",
            "Scenarios & Stress",
            "Data Quality",
        ]
    )

    # 1. Overview
    with tabs[0]:
        port_row = results.metrics_table.loc["Portfolio"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CAGR", f"{port_row['CAGR']:.2%}")
        c2.metric("Annual Vol", f"{port_row['Annual Vol']:.2%}")
        c3.metric("Sharpe Ratio", f"{port_row['Sharpe']:.2f}")
        c4.metric("Max Drawdown", f"{port_row['Max Drawdown']:.2%}")
        c5.metric("Calmar Ratio", f"{port_row['Calmar']:.2f}")

        col_l, col_r = st.columns([2.2, 1.0])
        with col_l:
            fig_cum = go.Figure()
            p_cum = cumulative_returns(results.portfolio_returns) * 100.0
            fig_cum.add_trace(
                go.Scatter(
                    x=p_cum.index,
                    y=p_cum.values,
                    name="Portfolio",
                    line=dict(color=ASSET_COLORS["portfolio"], width=2.5),
                )
            )
            if results.benchmark_returns is not None:
                b_cum = cumulative_returns(results.benchmark_returns) * 100.0
                fig_cum.add_trace(
                    go.Scatter(
                        x=b_cum.index,
                        y=b_cum.values,
                        name="Benchmark",
                        line=dict(color=ASSET_COLORS["benchmark"], dash="dash"),
                    )
                )
            for asset in results.config.portfolio.weights:
                if asset in results.returns.columns:
                    a_cum = cumulative_returns(results.returns[asset]) * 100.0
                    fig_cum.add_trace(
                        go.Scatter(
                            x=a_cum.index,
                            y=a_cum.values,
                            name=asset.capitalize(),
                            line=dict(color=ASSET_COLORS.get(asset, "#4b5563"), width=1.2),
                            opacity=0.7,
                        )
                    )
            fig_cum.update_layout(
                title="Cumulative Performance (%)",
                yaxis_title="Return (%)",
                hovermode="x unified",
                height=380,
            )
            st.plotly_chart(fig_cum, use_container_width=True)

        with col_r:
            w_df = pd.DataFrame(
                {
                    "Asset": [a.capitalize() for a in norm_w],
                    "Weight": list(norm_w.values()),
                }
            )
            fig_donut = px.pie(
                w_df,
                names="Asset",
                values="Weight",
                hole=0.55,
                title="Target Allocation",
                color="Asset",
                color_discrete_map={k.capitalize(): v for k, v in ASSET_COLORS.items()},
            )
            fig_donut.update_layout(height=380)
            st.plotly_chart(fig_donut, use_container_width=True)

        st.subheader("Core Metrics Summary")
        st.dataframe(
            results.metrics_table.style.format(
                {
                    "CAGR": "{:.2%}",
                    "Annual Vol": "{:.2%}",
                    "Sharpe": "{:.2f}",
                    "Sortino": "{:.2f}",
                    "Max Drawdown": "{:.2%}",
                    "Calmar": "{:.2f}",
                    "Beta": "{:.2f}",
                    "Tracking Error": "{:.2%}",
                    "Info Ratio": "{:.2f}",
                },
                na_rep="-",
            ),
            use_container_width=True,
        )

        if st.button("Generate Self-Contained HTML Factsheet"):
            out_file = Path(results.config.output.dir) / "factsheet.html"
            saved = generate_factsheet(results, out_file)
            st.success(f"Factsheet generated at {saved}")
            st.download_button(
                label="Download HTML Factsheet",
                data=saved.read_text(encoding="utf-8"),
                file_name="prism_risk_factsheet.html",
                mime="text/html",
            )

    # 2. Risk & Correlation
    with tabs[1]:
        col_a, col_b = st.columns(2)
        with col_a:
            roll_v = rolling_vol(results.portfolio_returns, window=roll_window) * 100.0
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(x=roll_v.index, y=roll_v.values, name=f"Rolling {roll_window}d Vol", line=dict(color="#1f77b4")))
            if results.ewma_vol_series is not None:
                ew = results.ewma_vol_series * 100.0
                fig_vol.add_trace(go.Scatter(x=ew.index, y=ew.values, name="EWMA Vol", line=dict(color="#111827", dash="dot")))
            fig_vol.update_layout(title="Annualized Volatility (%)", yaxis_title="Vol (%)", height=340)
            st.plotly_chart(fig_vol, use_container_width=True)

        with col_b:
            dd_pct = results.drawdown_series * 100.0
            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=dd_pct.index,
                    y=dd_pct.values,
                    fill="tozeroy",
                    name="Drawdown",
                    line=dict(color="#c0392b"),
                )
            )
            fig_dd.update_layout(title="Underwater Drawdown (%)", yaxis_title="Drawdown (%)", height=340)
            st.plotly_chart(fig_dd, use_container_width=True)

        dd_s = results.drawdown_stats
        st.info(
            f"**Max Drawdown**: {dd_s.depth:.2%} | **Peak**: {dd_s.peak_date.strftime('%Y-%m-%d')} | "
            f"**Trough**: {dd_s.trough_date.strftime('%Y-%m-%d')} | "
            f"**Recovery**: {dd_s.recovery_date.strftime('%Y-%m-%d') if dd_s.recovery_date else 'Unrecovered'} "
            f"({dd_s.duration_days} calendar days)"
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_corr = px.imshow(
                results.correlation_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Static Asset Correlation Matrix",
            )
            st.plotly_chart(fig_corr, use_container_width=True)
        with col_c2:
            asset_list = list(results.config.portfolio.weights.keys())
            if len(asset_list) >= 2:
                pair_a = st.selectbox("Asset A", asset_list, index=0)
                pair_b = st.selectbox("Asset B", asset_list, index=1)
                if pair_a != pair_b:
                    rc_series = rolling_correlation(
                        results.returns[pair_a],
                        results.returns[pair_b],
                        window=roll_window,
                    )
                    fig_rc = px.line(rc_series, title=f"Rolling {roll_window}d Correlation: {pair_a} vs {pair_b}")
                    fig_rc.update_yaxes(range=[-1, 1])
                    st.plotly_chart(fig_rc, use_container_width=True)

    # 3. VaR & Tail Risk
    with tabs[2]:
        st.subheader("VaR & Expected Shortfall (CVaR) Model Comparison")
        st.dataframe(results.var_table.style.format("{:.2%}"), use_container_width=True)

        h_v = historical_var(results.portfolio_returns, conf_level)
        h_cv = historical_cvar(results.portfolio_returns, conf_level)
        p_v = parametric_var(results.portfolio_returns, conf_level)

        fig_hist = px.histogram(
            results.portfolio_returns * 100.0,
            nbins=70,
            title=f"Daily Return Distribution vs {conf_level:.0%} VaR / CVaR",
            labels={"value": "Daily Return (%)"},
            color_discrete_sequence=["#1f77b4"],
        )
        fig_hist.add_vline(x=-h_v * 100.0, line_dash="dash", line_color="#c0392b", annotation_text=f"Hist VaR {h_v:.2%}")
        fig_hist.add_vline(x=-h_cv * 100.0, line_dash="solid", line_color="#900C3F", annotation_text=f"Hist CVaR {h_cv:.2%}")
        fig_hist.add_vline(x=-p_v * 100.0, line_dash="dot", line_color="#d4a017", annotation_text=f"Param VaR {p_v:.2%}")
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Kupiec POF & Christoffersen Conditional Coverage Backtest")
        st.dataframe(results.var_backtest, use_container_width=True)

        if results.garch_fit is not None:
            gf = results.garch_fit
            st.subheader("GARCH(1,1) Volatility Forecast & Conditional Trajectory")
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("GARCH Alpha (Shock)", f"{gf.alpha:.4f}")
            g2.metric("GARCH Beta (Memory)", f"{gf.beta:.4f}")
            g3.metric("Persistence (α + β)", f"{gf.persistence:.4f}")
            g4.metric("1-Day Forecast Vol (Ann)", f"{gf.forecast_vol_ann:.2%}")
            fig_garch = px.line(
                gf.conditional_volatility * 100.0,
                title="GARCH(1,1) Annualized Conditional Volatility (%)",
                labels={"value": "Annual Vol (%)", "index": "Date"},
            )
            st.plotly_chart(fig_garch, use_container_width=True)

        if results.rolling_var_hist is not None:
            roll_h = results.rolling_var_hist
            sub_r = results.portfolio_returns.loc[roll_h.index]
            breaches = sub_r[sub_r < -roll_h]
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=sub_r.index, y=sub_r.values * 100.0, name="Realized Return (%)", line=dict(color="#6c757d", width=1)))
            fig_bt.add_trace(go.Scatter(x=roll_h.index, y=-roll_h.values * 100.0, name="Rolling Hist VaR", line=dict(color="#c0392b")))
            fig_bt.add_trace(go.Scatter(x=breaches.index, y=breaches.values * 100.0, mode="markers", name=f"Breaches ({len(breaches)})", marker=dict(color="#e74c3c", size=7)))
            fig_bt.update_layout(title="Rolling VaR Exceedances Timeline", yaxis_title="Daily Return (%)", height=360)
            st.plotly_chart(fig_bt, use_container_width=True)

    # 4. Portfolio Strategies
    with tabs[3]:
        st.subheader("Walk-Forward Strategy Comparison (Zero Lookahead, Drift & Costs)")
        st.dataframe(results.strategy_table, use_container_width=True)

        if results.strategy_results:
            fig_strat = go.Figure()
            for strat_name, btr in results.strategy_results.items():
                cum = cumulative_returns(btr.portfolio_returns) * 100.0
                fig_strat.add_trace(go.Scatter(x=cum.index, y=cum.values, name=strat_name.replace("_", " ").title()))
            fig_strat.update_layout(title="Out-of-Sample Strategy Cumulative Returns (%)", yaxis_title="Return (%)", height=380)
            st.plotly_chart(fig_strat, use_container_width=True)

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                sel_strat = st.selectbox("Inspect Weights Over Time", options=list(results.strategy_results.keys()), index=3 if "risk_parity" in results.strategy_results else 0)
                w_time = results.strategy_results[sel_strat].weights_over_time * 100.0
                fig_w = px.area(w_time, title=f"Held Weights Over Time — {sel_strat.replace('_', ' ').title()}", labels={"value": "Weight (%)", "variable": "Asset"})
                st.plotly_chart(fig_w, use_container_width=True)
            with col_s2:
                rc_plot = results.risk_contributions.reset_index()
                fig_rc_bar = go.Figure()
                fig_rc_bar.add_trace(go.Bar(x=rc_plot["Asset"], y=rc_plot["Weight"] * 100.0, name="Capital Weight (%)", marker_color="#1f77b4"))
                fig_rc_bar.add_trace(go.Bar(x=rc_plot["Asset"], y=rc_plot["Percentage Risk Contribution"] * 100.0, name="Risk Contribution (%)", marker_color="#c0392b"))
                fig_rc_bar.update_layout(barmode="group", title="Baseline Capital vs Risk Contribution (%)", yaxis_title="Share (%)")
                st.plotly_chart(fig_rc_bar, use_container_width=True)

    # 5. Scenarios & Stress
    with tabs[4]:
        st.subheader("Configured Historical Crisis Replays & Hypothetical Stress Tests")
        st.dataframe(
            results.scenario_table.style.format({"Portfolio Impact": "{:.2%}", **{a: "{:.2%}" for a in norm_w}}, na_rep="-"),
            use_container_width=True,
        )

        st.subheader("Interactive Macro Shock Simulator")
        sc_c1, sc_c2, sc_c3 = st.columns(3)
        eq_shock = float(sc_c1.slider("Equity Shock (%)", -40, 20, -20, step=5)) / 100.0
        gold_shock = float(sc_c2.slider("Gold Shock (%)", -30, 30, 5, step=5)) / 100.0
        rates_shock = float(sc_c3.slider("Interest Rate Shift (bps)", -200, 300, 100, step=25))

        custom_res = apply_hypothetical_shock(
            name="Interactive Custom Stress",
            shocks={"equity": eq_shock, "gold": gold_shock, "rates_bp": rates_shock},
            assets_config=results.config.assets,
            weights=pd.Series(norm_w),
        )
        st.metric("Simulated Portfolio Impact", f"{custom_res.portfolio_impact:.2%}")

        if results.sensitivity_grids:
            st.subheader("2D Sensitivity Grids")
            for grid_name, grid_df in results.sensitivity_grids.items():
                fig_grid = px.imshow(
                    grid_df * 100.0,
                    text_auto=".1f",
                    color_continuous_scale="RdYlGn",
                    title=f"{grid_name} — Portfolio Impact (%)",
                    labels={"x": str(grid_df.columns.name), "y": str(grid_df.index.name), "color": "Impact (%)"},
                )
                st.plotly_chart(fig_grid, use_container_width=True)

    # 6. Data Quality
    with tabs[5]:
        dq = results.dq_report
        st.metric("Data Integrity Status", "PASSED" if dq.passed_checks else "WARNING")
        st.caption(f"Effective Sample: {dq.effective_start.strftime('%Y-%m-%d')} to {dq.effective_end.strftime('%Y-%m-%d')} ({dq.total_trading_days} trading days)")
        st.dataframe(format_quality_table(dq), use_container_width=True)
        if dq.notes:
            for note in dq.notes:
                st.warning(note)


if __name__ == "__main__":
    main()
