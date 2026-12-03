# Prism Risk Engine

> **Multi-Asset Portfolio Risk, Tail Risk & Scenario Engine**  
> *A tested, typed, lookahead-safe quantitative risk and portfolio-construction engine running on real multi-asset market data with CLI, self-contained HTML factsheet, and interactive Streamlit dashboard.*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prism-risk-engine.streamlit.app/)
[![CI](https://github.com/Nainilshah04/prism-risk-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Nainilshah04/prism-risk-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live Interactive Dashboard:** https://prism-risk-engine.streamlit.app/

---

## Scope: Risk & Allocation Engineering (Not Alpha Generation)

**Prism Risk Engine** is a quantitative **risk measurement, tail-risk validation, and portfolio-construction** platform—not a return-forecasting or alpha-generation system. Its pure analytical core (`metrics/`, `risk/`, `portfolio/`, `scenarios/`) is strictly separated from I/O, reporting, and UI:

1. **Data Ingestion & Calendar Hygiene** (`src/prismrisk/data/`): Fetches split/dividend-adjusted daily prices via `yfinance` (`NIFTYBEES.NS`, `GOLDBEES.NS`, `EBBETF0430.NS`, `^NSEI`, `USDINR=X`, `^GSPC`) with Parquet caching and a committed offline snapshot. Preserves exchange local trading dates (`tz_localize(None)`), anchors on the NSE portfolio trading calendar to prevent foreign/FX-holiday zero-return padding, and runs data-quality checks.
2. **Core Performance & Risk Metrics** (`src/prismrisk/metrics/`): Simple vs. log returns, CAGR, annualized/rolling/EWMA ($\lambda=0.94$) volatility, underwater drawdowns with peak/trough/recovery tracking, Sharpe, Sortino, Calmar, Beta, Tracking Error, Information Ratio, and rolling correlation.
3. **Tail Risk & Statistical Backtesting** (`src/prismrisk/risk/`): Historical, Parametric (Gaussian), Monte Carlo (Cholesky), and **GARCH(1,1) Filtered Historical Simulation (FHS)** VaR & CVaR, evaluated via 1-step-ahead rolling backtests using **Kupiec POF** (unconditional coverage) and **Christoffersen (1998)** (independence & joint conditional coverage) tests.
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

## Empirical Observations (`2020-01-02` to `2026-11-30`, 1,709 NSE Trading Days)

Evaluated on real adjusted daily prices for a baseline 60/20/20 Indian multi-asset allocation (`NIFTYBEES.NS` 60%, `GOLDBEES.NS` 20%, `EBBETF0430.NS` BHARAT Bond Apr 2030 20%), anchored strictly to the NSE trading calendar (`0.0%–0.1%` raw missingness; `<1.5%` zero-return days on all portfolio assets):

* **Baseline Descriptive Metrics**: `13.27%` CAGR, `10.47%` Annual Vol, `0.64` Sharpe ($R_f=6.5\%$), `-23.68%` Max Drawdown (vs. `^NSEI` `11.80%` CAGR, `17.76%` Vol, `0.36` Sharpe, `-38.44%` Max Drawdown). *(Note: Over this specific 7-year window, gold returned `17.49%` CAGR—this drawdown/volatility reduction reflects asset-class diversification and favorable gold macro conditions, **not** predictive skill or alpha.)*
* **GARCH(1,1) Volatility Dynamics**: $\alpha = 0.1301$, $\beta = 0.8323$, **persistence $\alpha + \beta = 0.9624$**, 1-day annualized conditional vol forecast `8.49%`.
* **Historical & Hypothetical Stress Replays**:
  * **COVID Crash (`2020-02-19` to `2020-03-23`)**: Portfolio `-22.99%` (`equity: -34.41%`, `gold: -3.10%`, `debt: -2.95%`).
  * **2022 Rate Hikes (`2022-01-03` to `2022-06-30`)**: Portfolio `-4.17%` (`equity: -8.62%`, `gold: +5.50%`, `debt: -1.18%`).
  * **Rates +100bp Shock (Duration 3.5, Convexity 14.0)**: Debt `-3.43%`, Portfolio `-0.69%`; combined `Equity -20% & Rates +100bp`: Portfolio `-12.69%`.

### 1. Tail Risk Backtest: Gaussian 99% VaR Failure vs. Historical Calibration (1,456 Out-of-Sample Days)

| Model | Confidence | Observed Breaches | Expected Breaches | Breach Rate | Kupiec $p$-value | Kupiec | Christoffersen Ind $p$-value | Joint CC Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Historical VaR** | **95%** | 78 | 72.8 | 5.36% | 0.5363 | **PASS** | 0.0756 | **PASS** |
| **Historical VaR** | **99%** | 17 | 14.6 | 1.17% | 0.5313 | **PASS** | 0.1912 | **PASS** |
| **Parametric VaR** | **95%** | 72 | 72.8 | 4.95% | 0.9232 | **PASS** | 0.4476 | **PASS** |
| **Parametric VaR** | **99%** | **32** | 14.6 | **2.20%** | **0.0001** | **REJECT** | 0.7336 | **REJECT** |

* **Key Takeaway**: Gaussian Parametric VaR passes at 95% ($p = 0.9232$) but is **statistically rejected at 99%** (`32` breaches vs. `14.6` expected; `2.20%` breach rate vs. `1.00%` target, $p = 0.0001$) because real market returns exhibit fat tails. Empirical **Historical 99% VaR** (`1.78%` vs. Gaussian `1.48%`) passes both Kupiec POF and Christoffersen Conditional Coverage.

![Tail Risk Comparison](docs/var_tail_risk_comparison.png)

### 2. Walk-Forward Strategy Comparison (252d Lookback, Monthly Rebalance, Ledoit-Wolf, 10 bps Cost)

| Strategy | CAGR | Annual Vol | Sharpe ($R_f=6.5\%$) | Max Drawdown | Calmar | Annual Turnover | Total Costs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Equal Weight (1/N)** | 11.79% | 7.89% | 0.65 | -12.83% | 0.92 | 43.7% | 25.2 bps |
| **Inverse Volatility** | 9.10% | 4.20% | 0.60 | -5.43% | 1.68 | 48.1% | 27.8 bps |
| **Min Variance** | 8.83% | **3.93%** | 0.57 | **-4.88%** | **1.81** | 44.3% | 25.6 bps |
| **Risk Parity (ERC)** | 9.50% | 4.80% | 0.60 | -7.09% | 1.34 | 49.8% | 28.8 bps |
| **Max Sharpe** | 10.38% | 11.74% | 0.36 | -22.90% | 0.45 | **369.9%** | **213.7 bps** |

* **Key Takeaway (Mean-Estimation Instability)**: Optimizing noisy trailing sample means $\mu$ makes `Max Sharpe` chase trailing winners, generating **369.9% annual turnover**, **213.7 bps** in transaction drag, and a **-22.90%** drawdown—underperforming 1/N Equal Weight (`11.79%` CAGR, `0.65` Sharpe) and covariance-only allocators (`Min Variance`: `-4.88%` MDD, `1.81` Calmar; `Risk Parity`: `-7.09%` MDD, `0.60` Sharpe) out-of-sample.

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

## Honest Limitations & Scope Boundaries

1. **Single-Regime / 7-Year Sample Window (`2020–2026`)**: Bounded by `EBBETF0430.NS` inception (`2019-12-30`) and pre-2020 NSE ETF split glitches on Yahoo Finance (`NIFTYBEES.NS` 10:1 and `GOLDBEES.NS` 100:1 in Dec 2019). The sample captures one major equity crash (COVID-19) and one global rate-hike cycle (2022), so backtest figures should not be extrapolated across multi-decade regimes.
2. **Diversification vs. Alpha**: This is a risk/allocation project, not an alpha engine. The 60/20/20 portfolio's higher Sharpe vs. `^NSEI` over 2020–2026 benefited significantly from strong gold performance (`17.49%` CAGR), not forecasting skill.
3. **Static & Linear Stress Sensitivities**: Hypothetical macro shocks use static configured factor betas and second-order bond duration/convexity approximations. Unconfigured factors (e.g., `fx_inr` without declared asset FX sensitivity) evaluate to `0.0%` rather than fitting hidden regressions.
4. **Gaussian Assumptions & Daily Close Only**: Parametric VaR, Cholesky Monte Carlo, and GARCH(1,1) MLE assume Gaussian innovations (only Historical VaR and FHS residual resampling preserve empirical skewness/kurtosis). No intraday data, market impact, or broker execution is modeled.
5. **Research Software, Not Investment Advice**: Outputs describe historical statistical risk and allocation mechanics only.

---

## License

MIT License. Built by [Nainil Shah](https://github.com/Nainilshah04).
