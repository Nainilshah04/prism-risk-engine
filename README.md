# Prism Risk Engine

> **Multi-Asset Portfolio Risk, Tail Risk & Scenario Engine**  
> *A tested, typed, lookahead-safe quantitative risk engine with CLI, self-contained HTML factsheet, and interactive Streamlit dashboard.*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prism-risk-engine.streamlit.app/)
[![CI](https://github.com/Nainilshah04/prism-risk-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Nainilshah04/prism-risk-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live Interactive Dashboard:** https://prism-risk-engine.streamlit.app/

---

## What It Actually Does

**Prism Risk Engine** is a modular quantitative portfolio risk and backtesting engine built around a pure analytical core (`metrics/`, `risk/`, `portfolio/`, `scenarios/`) separated from I/O, reporting, and UI:

1. **Data Ingestion & Quality Audits** (`src/prismrisk/data/`): Fetches adjusted close prices via `yfinance` with local Parquet caching (or runs 100% offline from a committed Parquet snapshot), aligns trading calendars with capped forward-fill, and audits missingness, gaps, zero-return streaks, and $>4\sigma$ outliers.
2. **Core Performance & Risk Metrics** (`src/prismrisk/metrics/`): Simple vs. log returns, CAGR, annualized/rolling/EWMA ($\lambda=0.94$) volatility, underwater drawdown series with peak/trough/recovery tracking, Sharpe, Sortino, Calmar, Beta, Tracking Error, Information Ratio, and rolling correlation.
3. **Tail Risk & Statistical Backtesting** (`src/prismrisk/risk/`): Historical, Parametric (Gaussian), Monte Carlo (Cholesky), and **GARCH(1,1) Filtered Historical Simulation (FHS)** VaR & CVaR, validated via 1-step-ahead rolling backtests using both the **Kupiec POF** (unconditional coverage) and **Christoffersen (1998)** (independence & joint conditional coverage) tests.
4. **Lookahead-Free Walk-Forward Allocation** (`src/prismrisk/portfolio/`): Backtests Equal Weight, Inverse Volatility, Minimum Variance, Risk Parity (ERC), and Max Sharpe using Ledoit-Wolf covariance shrinkage, daily inter-rebalance weight drift, and proportional transaction costs (bps).
5. **Stress Testing & Scenario Analysis** (`src/prismrisk/scenarios/`): Historical window replays, factor-sensitivity macro shocks, fixed-income modified duration/convexity approximations, and 2D sensitivity grids.
6. **Reporting & Interactive UI** (`src/prismrisk/reporting/`, `src/prismrisk/app/`): Generates a self-contained 2-page HTML factsheet with Base64-embedded charts and serves a 6-tab interactive Plotly/Streamlit dashboard.

---

## Quickstart

```bash
# 1. Clone and install in editable mode
git clone https://github.com/Nainilshah04/prism-risk-engine.git && cd prism-risk-engine
pip install -e . && pip install -r requirements-dev.txt

# 2. Run lint, strict type checks, and full test suite (85%+ coverage gate)
python -m ruff check src tests
python -m mypy src tests
python -m pytest --cov=src/prismrisk --cov-fail-under=85 tests/
```

Run the CLI, generate the HTML factsheet, or launch the live Streamlit app:

```bash
# Data quality audit (offline snapshot)
python -m prismrisk.cli check-data --config configs/demo.yaml --offline

# Walk-forward strategy backtest (offline snapshot)
python -m prismrisk.cli run --config configs/demo.yaml --offline

# Generate self-contained HTML factsheet -> outputs/factsheet.html
python -m prismrisk.cli report --config configs/demo.yaml --offline

# Launch interactive Streamlit dashboard -> http://localhost:8501
python -m streamlit run src/prismrisk/app/streamlit_app.py
```

*(Pass `--online` to `check-data`, `run`, or `report`—or toggle off "Offline Snapshot Mode" in the Streamlit sidebar—to pull real market data from Yahoo Finance via `yfinance`.)*

---

## Measured Results on Offline Snapshot (`configs/demo.yaml`)

> **Important Honesty Note on Dataset**: `data/snapshot/market_data_snapshot.parquet` is a **committed synthetic multi-asset dataset** (1,566 business days, `2018-01-01` to `2024-01-01`) included so CI and offline demos run deterministically without network access. It is **not** actual historical NSE/Yahoo market data—for real market analysis, run with `--online`.

### Baseline 60/20/20 Portfolio & Tail Risk (1,314 Out-of-Sample Days)

* **Portfolio**: `10.53%` CAGR, `11.03%` Annual Vol, `0.39` Sharpe ($R_f=6.5\%$), `-21.08%` Max Drawdown, `0.50` Calmar.
* **GARCH(1,1) Fit**: $\alpha = 0.1888$, $\beta = 0.5000$, persistence $\alpha+\beta = 0.6888$, 1-day annualized vol forecast `22.04%`.

| Model | Confidence | Observed Breaches | Expected Breaches | Breach Rate | Kupiec $p$-value | Kupiec | Christoffersen Ind $p$-value | Joint CC Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Historical VaR** | **95%** | 60 | 65.7 | 4.57% | 0.4681 | **PASS** | 0.1959 | **PASS** |
| **Historical VaR** | **99%** | 16 | 13.1 | 1.22% | 0.4415 | **PASS** | 0.5296 | **PASS** |
| **Parametric VaR** | **95%** | 54 | 65.7 | 4.11% | 0.1285 | **PASS** | 0.0907 | **PASS** |
| **Parametric VaR** | **99%** | 9 | 13.1 | 0.69% | 0.2246 | **PASS** | 0.7244 | **PASS** |

![Tail Risk Comparison](docs/var_tail_risk_comparison.png)

### Walk-Forward Strategy Comparison (252d Lookback, Monthly Rebalance, Ledoit-Wolf, 10 bps Cost)

| Strategy | CAGR | Annual Vol | Sharpe ($R_f=6.5\%$) | Max Drawdown | Calmar | Annual Turnover | Total Costs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Equal Weight (1/N)** | 7.71% | 7.47% | 0.19 | -11.12% | 0.69 | 47.8% | 24.9 bps |
| **Inverse Volatility** | 6.36% | 3.52% | -0.02 | -5.02% | 1.27 | 36.2% | 18.9 bps |
| **Min Variance** | 5.89% | **3.48%** | -0.15 | **-4.49%** | **1.31** | 37.6% | 19.6 bps |
| **Risk Parity (ERC)** | 6.22% | 3.50% | -0.06 | -4.86% | 1.28 | 36.6% | 19.1 bps |
| **Max Sharpe** | 7.45% | 10.53% | 0.14 | -20.85% | 0.36 | **327.9%** | **170.8 bps** |

**What the numbers honestly show**:
* **Max Sharpe instability**: Optimizing noisy trailing sample means $\mu$ produces **327.9% annual turnover**, **170.8 bps** in fee drag, and a **-20.85%** drawdown—worse risk-adjusted stability than simple 1/N Equal Weight.
* **Negative Sharpe on defensive strategies**: In the committed synthetic snapshot, `debt` (`5.63%` CAGR) and `gold` (`-2.27%` CAGR) return less than the configured `6.50%` risk-free hurdle, pulling Sharpe ratios slightly negative for covariance-based low-vol allocators (`Min Variance`, `Risk Parity`, `Inverse Vol`) even though they cut max drawdown by more than half (`-4.49%` to `-5.02%` vs `-11.12%`).

---

## Project Structure

```text
prism-risk-engine/
├── .github/workflows/ci.yml           # Ruff, MyPy, and Pytest (85% coverage gate)
├── configs/
│   ├── demo.yaml                      # Multi-asset portfolio, VaR, and strategy config
│   └── scenarios.yaml                 # Crisis windows, macro shocks, and 2D stress grids
├── data/
│   ├── raw/                           # Local yfinance Parquet cache (gitignored)
│   └── snapshot/                      # Committed synthetic snapshot for offline CI/testing
├── docs/                              # PRD, architecture, math specs, rules, ADRs
├── notebooks/                         # Exploratory validation notebook
├── scripts/                           # Standalone tail-risk figure generation
├── src/prismrisk/
│   ├── app/streamlit_app.py           # 6-tab interactive Streamlit & Plotly dashboard
│   ├── data/                          # Providers (yfinance/snapshot), cache, calendar, DQ
│   ├── metrics/                       # Returns, vol, drawdowns, ratios, correlation
│   ├── portfolio/                     # Ledoit-Wolf cov, optimizers, walk-forward engine
│   ├── reporting/                     # Matplotlib charts & Jinja2 HTML factsheet
│   ├── risk/                          # VaR/CVaR, Kupiec & Christoffersen, GARCH(1,1) FHS
│   ├── scenarios/                     # Historical replays, duration/convexity, 2D grids
│   ├── pipeline.py                    # Unified run_analysis(config) -> Results orchestrator
│   ├── cli.py                         # Typer CLI (check-data, refresh-data, run, report, app)
│   ├── config.py                      # Pydantic v2 validation schemas
│   └── models.py                      # Domain dataclasses
└── tests/                             # Unit & integration tests (92 tests, ~93% coverage)
```

---

## Honest Limitations & Known Caveats

1. **Offline Snapshot Is Synthetic**: `data/snapshot/market_data_snapshot.parquet` is synthetic price data for reproducible offline testing. Crisis replays (e.g., COVID crash `-3.91%` in the snapshot) only reflect real market severity when run in `--online` mode against live `yfinance` data.
2. **ETF Proxy & Total-Return Distortion (`LIQUIDBEES.NS`)**: Raw price feeds for dividend-reinvesting or daily-IDCW liquid ETFs understate total return unless adjusted/synthetic yield is modeled; `synthetic_yield` is declared in config but `YFinanceProvider` currently ingests close prices directly without synthesizing yield accrual.
3. **Static & Linear Stress Sensitivities**: Hypothetical macro shocks rely on static configured factor betas and second-order bond duration/convexity approximations. Unconfigured factors (e.g., `fx_inr` when no asset declares `fx_inr` sensitivity) produce `0.0%` impact rather than estimating hidden cross-asset regressions.
4. **Gaussian Assumptions in Parametric/MC/GARCH**: Standard Parametric VaR, Cholesky Monte Carlo, and GARCH(1,1) MLE use Gaussian innovations (only Historical VaR and FHS residual resampling preserve empirical fat tails and skewness).
5. **Daily Close Only / No Execution Engine**: No intraday data, bid-ask spread modeling, market impact, tax lot accounting, or broker connectivity.
6. **Research Tool, Not Investment Advice**: Outputs describe historical statistical risk and allocation mechanics only.

---

## License

MIT License. Built by [Nainil Shah](https://github.com/Nainilshah04).
