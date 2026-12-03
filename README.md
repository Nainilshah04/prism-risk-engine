# Prism Risk Engine

> **Multi-Asset Portfolio Risk, Tail Risk & Scenario Engine**  
> *A tested, typed, lookahead-safe quantitative risk engine running on real multi-asset market data with CLI, self-contained HTML factsheet, and interactive Streamlit dashboard.*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prism-risk-engine.streamlit.app/)
[![CI](https://github.com/Nainilshah04/prism-risk-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Nainilshah04/prism-risk-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live Interactive Dashboard:** https://prism-risk-engine.streamlit.app/

---

## What It Does

**Prism Risk Engine** is a modular quantitative portfolio risk and backtesting engine built around a pure analytical core (`metrics/`, `risk/`, `portfolio/`, `scenarios/`) decoupled from I/O, reporting, and UI:

1. **Data Ingestion & Quality Audits** (`src/prismrisk/data/`): Fetches split/dividend-adjusted daily close prices via `yfinance` (`NIFTYBEES.NS`, `GOLDBEES.NS`, `LIQUIDBEES.NS`, `^NSEI`, `USDINR=X`, `^GSPC`) with Parquet caching and an offline committed real-market snapshot, aligns business-day calendars with capped forward-fill, and audits gaps, zero-return days, and $>4\sigma$ outliers.
2. **Core Performance & Risk Metrics** (`src/prismrisk/metrics/`): Simple vs. log returns, CAGR, annualized/rolling/EWMA ($\lambda=0.94$) volatility, underwater drawdown series with peak/trough/recovery tracking, Sharpe, Sortino, Calmar, Beta, Tracking Error, Information Ratio, and rolling correlation.
3. **Tail Risk & Statistical Backtesting** (`src/prismrisk/risk/`): Historical, Parametric (Gaussian), Monte Carlo (Cholesky), and **GARCH(1,1) Filtered Historical Simulation (FHS)** VaR & CVaR, validated via 1-step-ahead rolling backtests using **Kupiec POF** (unconditional coverage) and **Christoffersen (1998)** (independence & joint conditional coverage) tests.
4. **Lookahead-Free Walk-Forward Allocation** (`src/prismrisk/portfolio/`): Backtests Equal Weight, Inverse Volatility, Minimum Variance, Risk Parity (ERC), and Max Sharpe using Ledoit-Wolf covariance shrinkage, daily inter-rebalance weight drift, and proportional transaction costs (bps).
5. **Stress Testing & Scenario Analysis** (`src/prismrisk/scenarios/`): Historical crisis replays (2020 COVID crash, 2022 rate hikes), factor-sensitivity macro shocks, fixed-income modified duration/convexity approximations, and 2D sensitivity grids.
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
# Data quality audit (committed real-market Parquet snapshot)
python -m prismrisk.cli check-data --config configs/demo.yaml --offline

# Walk-forward strategy backtest
python -m prismrisk.cli run --config configs/demo.yaml --offline

# Generate self-contained HTML factsheet -> outputs/factsheet.html
python -m prismrisk.cli report --config configs/demo.yaml --offline

# Launch interactive Streamlit dashboard -> http://localhost:8501
python -m streamlit run src/prismrisk/app/streamlit_app.py
```

*(Pass `--online` to `check-data`, `run`, or `report`—or toggle off "Offline Snapshot Mode" in the Streamlit sidebar—to refresh directly from Yahoo Finance via `yfinance`.)*

---

## Empirical Findings on Real Market Data (`2020-01-02` to `2026-11-30`)

Using real adjusted daily prices for the 60/20/20 Indian multi-asset portfolio (`NIFTYBEES.NS` 60%, `GOLDBEES.NS` 20%, `LIQUIDBEES.NS` 20%; **1,793 aligned trading days**):

* **Portfolio vs. Nifty 50 Benchmark**: `11.59%` CAGR (`9.85%` Vol, `0.52` Sharpe at $R_f=6.5\%$, `-21.89%` Max Drawdown) vs. `^NSEI` `10.96%` CAGR (`16.74%` Vol, `0.33` Sharpe, `-36.90%` Max Drawdown).
* **GARCH(1,1) Volatility Dynamics**: $\alpha = 0.0647$, $\beta = 0.9128$, **persistence $\alpha + \beta = 0.9775$** (strong volatility clustering), 1-day annualized conditional vol forecast `7.77%`.
* **Historical Crisis Replays**:
  * **COVID Crash (`2020-02-19` to `2020-03-23`)**: Portfolio `-21.77%` (`equity: -33.90%`, `gold: -0.87%`, `debt: +0.21%`).
  * **2022 Rate Hikes (`2022-01-03` to `2022-06-30`)**: Portfolio `-3.46%` (`equity: -8.60%`, `gold: +6.94%`, `debt: +1.25%`).

### 1. Tail Risk Backtest: Why Gaussian Parametric 99% VaR Fails (1,541 Out-of-Sample Days)

| Model | Confidence | Observed Breaches | Expected Breaches | Breach Rate | Kupiec $p$-value | Kupiec | Christoffersen Ind $p$-value | Joint CC Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Historical VaR** | **95%** | 86 | 77.0 | 5.58% | 0.3012 | **PASS** | 0.6894 | **PASS** |
| **Historical VaR** | **99%** | 21 | 15.4 | 1.36% | 0.1741 | **PASS** | 0.4459 | **PASS** |
| **Parametric VaR** | **95%** | 80 | 77.0 | 5.19% | 0.7274 | **PASS** | 0.2185 | **PASS** |
| **Parametric VaR** | **99%** | **38** | 15.4 | **2.47%** | **0.0000** | **REJECT** | 0.1654 | **REJECT** |

* **Key Insight**: Gaussian Parametric VaR passes at 95% ($p = 0.7274$) but **catastrophically fails at 99%** (`38` breaches vs. `15.4` expected; `2.47%` realized rate vs. `1.00%` target, $p < 0.0001$) because equity crashes exhibit fat tails and negative skewness. Empirical **Historical 99% VaR** (`1.78%` vs. Gaussian `1.40%`) passes both Kupiec POF and Christoffersen Conditional Coverage.

![Tail Risk Comparison](docs/var_tail_risk_comparison.png)

### 2. Walk-Forward Strategy Comparison (252d Lookback, Monthly Rebalance, Ledoit-Wolf, 10 bps Cost)

| Strategy | CAGR | Annual Vol | Sharpe ($R_f=6.5\%$) | Max Drawdown | Calmar | Annual Turnover | Total Costs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Equal Weight (1/N)** | 10.51% | 7.21% | 0.55 | -11.09% | 0.95 | 41.1% | 25.1 bps |
| **Inverse Volatility** | 6.25% | 3.21% | -0.06 | -4.88% | 1.28 | 32.5% | 19.9 bps |
| **Min Variance** | 6.00% | **2.93%** | -0.15 | **-4.13%** | **1.45** | 40.0% | 24.5 bps |
| **Risk Parity (ERC)** | 6.59% | 3.55% | 0.04 | -5.52% | 1.19 | 48.9% | 29.9 bps |
| **Max Sharpe** | 9.34% | 12.22% | 0.28 | -26.18% | 0.36 | **402.2%** | **245.8 bps** |

* **Max Sharpe Estimation Error**: Optimizing noisy sample means $\mu$ induces **402.2% annual turnover**, **245.8 bps** of transaction drag, and a **-26.18%** drawdown—underperforming simple 1/N Equal Weight (`10.51%` CAGR, `0.55` Sharpe) out-of-sample.
* **Why Defensive Allocators Have Near-Zero/Negative Sharpe**: `Min Variance` (`2.93%` vol, `-4.13%` MDD) and `Inverse Vol` (`3.21%` vol, `-4.88%` MDD) allocate heavily to `LIQUIDBEES.NS`, whose raw Yahoo Finance feed understates total return (see Limitation #1 below), pulling returns near/below the `6.50%` risk-free hurdle.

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
│   └── snapshot/                      # Committed real yfinance Parquet snapshot (2019-12 to 2026-11)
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
└── tests/                             # Unit & integration tests (93 tests, ~93% coverage)
```

---

## Honest Limitations & Known Caveats

1. **`LIQUIDBEES.NS` Total-Return Proxy Artifact**: `LIQUIDBEES.NS` distributes returns via daily IDCW units while maintaining a ~₹1,000 NAV; Yahoo Finance's `auto_adjust=True` feed misses recent daily accruals (`3.03%` CAGR, `63.4%` zero-return days), understating true cash/liquid ETF returns in long-only defensive portfolios.
2. **Pre-2020 NSE ETF Split Glitches in Yahoo Finance**: `NIFTYBEES.NS` (10:1 split) and `GOLDBEES.NS` (100:1 split) exhibit unadjusted split ticks in Dec 2019 on Yahoo Finance; `configs/demo.yaml` starts from `2020-01-01` to preserve clean post-split series while capturing the Feb–Mar 2020 COVID crash and 2022 rate cycle.
3. **Static & Linear Stress Sensitivities**: Hypothetical macro shocks rely on static configured factor betas and second-order bond duration/convexity approximations. Unconfigured factors (e.g., `fx_inr` when no asset declares `fx_inr` sensitivity) evaluate to `0.0%` rather than fitting hidden cross-asset regressions.
4. **Cross-Calendar Zero-Return Padding**: Aligning NSE (`NIFTYBEES.NS`), NYSE (`^GSPC`), and FX (`USDINR=X`) on a unified business-day index introduces ~24% single-exchange holiday forward-fills.
5. **Gaussian Innovations & Daily Close Only**: Parametric VaR, Cholesky Monte Carlo, and GARCH(1,1) MLE assume Gaussian innovations (only Historical VaR and FHS residual resampling preserve empirical skewness/kurtosis). No intraday data, market impact, or broker execution is modeled.
6. **Research Software, Not Investment Advice**: Outputs describe historical statistical risk and allocation mechanics only.

---

## License

MIT License. Built by [Nainil Shah](https://github.com/Nainilshah04).
