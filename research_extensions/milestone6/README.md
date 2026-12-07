# Milestone 6 · Portfolio stress testing

The stress study evaluates the six saved primary-cost portfolios using three distinct views of risk.

**Historical episodes.** Use the actual net daily paths and original trades over 20 February–30 April 2020 and 3 January–30 December 2022. Window wealth is rebased to its value before the first included return. The figures and metrics are retrospective. The sample sizes are especially small for estimating daily tails. [Episode returns and risk](../../results/stress/m6_historical_crisis_performance.csv)

**Hypothetical shocks.** Mark the actual post-close holdings on 2 December 2019, 1 December 2021 and 4 December 2024 under three one-session shock vectors. The scenarios cover an equity-led crash, an inflation and rates selloff and a broad liquidity selloff. Cash has zero shock return and there are no trades or extra costs. Scenario losses depend on the date and the portfolio’s actual drifted exposures. [Shock vectors](../../results/stress/m6_hypothetical_scenario_definitions.csv) · [Portfolio losses](../../results/stress/m6_hypothetical_shocks.csv)

**Covariance stress.** Hold the same actual exposures fixed. Scale each model’s ETF volatility forecasts by 1.0, 1.5 or 2.0 and blend the original shrunk correlation matrix 0%, 50% or 100% toward a matrix with 0.80 off-diagonal correlations. Evaluate the full grid of 648 portfolio cases. The risk measure is an annualised covariance-based volatility, and the equicorrelation target can lower individual correlations initially above 0.80. [Covariance results](../../results/stress/m6_covariance_stress_risk.csv) · [Frozen stress protocol](../../results/stress/m6_stress_configuration.json)

The analyses assign no scenario probabilities or significance tests. The historical windows, deterministic one-session losses and modelled volatilities answer different questions.

## Historical replay

Run both commands from the original research workspace with the verified v1–v3 and main backtest artifacts available.

```sh
python -m research_extensions.milestone6
python -m research_extensions.milestone6.completion
```

The second command verifies the first bundle and publishes the same numerical study with an explicit scenario-definition table and additional presentation figures. The completion record for those additions was made after the initial stress outcomes. [Archival requirements](../../docs/reproduction.md#historical-verification-and-extensions)
