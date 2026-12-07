# Portfolio Risk Forecasting

**Do more accurate volatility forecasts improve portfolio risk management and historical investment outcomes?**

This Python study compares four variance forecasts and six allocation strategies across US equities, long-term US Treasuries, gold and real estate. GARCH had the lowest test-period QLIKE for each ETF in the forecast comparison used for allocation. EWMA minimum variance had the lowest realised volatility, the highest annualised growth and the shallowest maximum drawdown in the primary historical backtest.

## Forecasting

The investment universe is **SPY** (US equities), **TLT** (long-term US Treasuries), **GLD** (gold) and **VNQ** (US real estate). The pipeline converts split- and dividend-adjusted closes to simple returns, forecasts variance, forms covariance matrices and target weights, then simulates delayed execution and evaluates realised risk.

At each decision close, the target is the **average daily squared simple return over the next 21 trading sessions**.

| Model | Variance forecast |
|---|---|
| Historical252 | Mean of the last 252 squared returns |
| EWMA | Recursion with decay 0.94 and a flat forward variance path |
| GARCH(1,1) | Zero-mean Gaussian fit on expanding history, averaging 21 analytic daily variance forecasts |
| XGBoost | Separate squared-error regression per ETF on eight trailing risk features, fit only on labels fully observed by the forecast close |

Chronological walk-forward evaluation uses 36 disjoint validation blocks (2018–2020) and 68 disjoint test blocks (2021–September 2026). Validation QLIKE selects the XGBoost depth per ETF before test evaluation. QLIKE is `log(forecast) + realised / forecast`, with lower values preferred. The main portfolio study uses **XGBoost-SquaredError-v2**. The earlier log-target study and later v3 tuning are separate experiments. [Forecast scores by ETF](results/forecasting/ml_v2_model_comparison.csv) · [Methodology](docs/methodology.md#variance-forecasting)

## Portfolio construction and execution

At each origin, the trailing 252-session sample correlation matrix is shrunk 10% toward the identity. For each model, the covariance forecast is $D(0.9C + 0.1I)D$, where $D$ contains the square roots of that model’s variance forecasts.

The benchmarks are **Equal Weight** and **capped Inverse Historical Volatility**. The other four strategies minimise portfolio variance under the Historical252, EWMA, GARCH or XGBoost covariance forecast. Each constrained quadratic programme uses long-only, fully invested weights and a 40% per-ETF cap at rebalancing. Holdings can drift above the cap between trades.

Targets are set approximately every 21 sessions and execute at the next session’s close. Existing holdings earn that session’s return. The trade is self-financing and costs 10 basis points per dollar bought or sold, including the initial purchase. The simulation starts in cash, carries holdings through the validation/test boundary and marks the final positions to market. It also reports 0, 5 and 20 basis point cost scenarios. [Allocation and backtest methodology](docs/methodology.md#portfolio-construction)

## Historical backtest

The test spans **4 January 2021–10 September 2026** (1,428 sessions). Results are net of the primary 10-basis-point cost. The final 14 price sessions fall outside the last complete forecast block.

| Portfolio | Annualised growth | Annualised volatility | Maximum drawdown |
|---|---:|---:|---:|
| Equal Weight | 6.949% | 11.478% | −25.219% |
| Inverse Historical Volatility | 6.587% | 10.992% | −24.816% |
| Historical252 Minimum Variance | 6.960% | 10.641% | −24.040% |
| EWMA Minimum Variance | 8.128% | 10.181% | −21.626% |
| GARCH Minimum Variance | 7.864% | 10.276% | −22.486% |
| XGBoost Minimum Variance | 6.340% | 10.529% | −25.693% |

GARCH minimum variance reduced annualised volatility by **1.20 percentage points**, or **10.5% relative to Equal Weight**. For this prespecified pair, the familywise-adjusted moving-block bootstrap interval for the volatility difference was −1.76 to −0.65 percentage points, conditional on the realised daily paths. EWMA’s observed growth ranking is descriptive. ETF forecast loss, realised risk and simulated growth measure different outcomes. [Full backtest summary](results/backtest/m5_performance_summary.csv) · [Volatility intervals](results/backtest/m5_volatility_uncertainty.csv)

![Net wealth for all six strategies in validation and test, rebased to one in each panel](results/backtest/figures/18_m5_net_wealth.png)

[Realised volatility by strategy](results/backtest/figures/19_m5_realised_volatility.png) · [Maximum drawdown magnitude by strategy](results/backtest/figures/20_m5_maximum_drawdown.png)

## Research extensions

**Milestone 6 stress testing** uses the saved 10-basis-point portfolios to examine the COVID-19 market shock and the 2022 inflation and rate shock. It also applies three deterministic one-session shocks to actual end-of-day holdings and stresses portfolio covariance by increasing volatility and blending correlations toward 0.80. The losses below are scenario marks at three snapshots. [Stress methodology and results](research_extensions/milestone6/README.md)

![Hypothetical one-session losses by strategy, scenario and holdings snapshot](results/stress/figures/03_m6_hypothetical_losses.png)

**XGBoost-Tuned-v3** evaluates eight candidate configurations in a separate forecasting study. The selected settings changed the VNQ forecasts and left the other three ETF forecasts identical to v2. The comparisons did not establish a broad forecasting advantage. The original portfolio backtest uses v2 throughout. [Tuning methodology and results](research_extensions/xgboost_v3/README.md)

## Repository

| Path | Contents |
|---|---|
| [`src/portfolio_risk/`](src/portfolio_risk/) | Data ingestion, features, forecasting, covariance and optimisation, execution, evaluation and CLI |
| [`research_extensions/`](research_extensions/) | Milestone 6 stress testing and exploratory XGBoost v3 |
| [`tests/`](tests/) and [`audit/`](audit/) | Regression tests and independent numerical verification scripts |
| [`results/`](results/) | Selected figures, aggregate tables and frozen specifications copied from the verified study |
| [`docs/`](docs/) | Methodology and reproduction instructions |

## Install and reproduce

Run these commands from the repository root with Python 3.12. On macOS, the pinned XGBoost wheel also requires the OpenMP runtime. [Platform setup](docs/reproduction.md#environment-and-offline-checks)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt -e .
python -m pytest -q
python -m pytest audit/test_adversarial.py -q
```

The lock records the original macOS environment. The offline checks use synthetic fixtures and skip checks that require the complete historical archive. The main pipeline also accepts a locally supplied adjusted-close CSV, so reproduction can use market data obtained under the reader’s own access rights. The archived results use a specific October 2026 download vintage. [Data schema, pipeline commands and archival requirements](docs/reproduction.md)

## Limitations

This is a retrospective adjusted-close proxy backtest. The fill convention and fees are assumptions, and the simulation omits taxes, cash yield, market impact and additional slippage. Four hand-selected surviving ETFs and a single revised-history data vintage limit generalisation. Earlier forecast results had already been inspected before the corrected XGBoost experiment and portfolio study. The estimates, confidence intervals and scenario results describe this sample and provide no basis for projecting live investment returns.
