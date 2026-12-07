# Research methodology

## Data and information timing

Daily simple returns use split- and dividend-adjusted closes. Ingestion requires all XNYS sessions in the fixed date range and rejects missing, duplicate, nonfinite or nonpositive prices. The initial data and descriptive risk stage uses ten ETFs. The chronological variance, allocation and portfolio studies use only SPY, TLT, GLD and VNQ. The descriptive ten-ETF, daily rebalanced benchmark is a different portfolio from the four-ETF scheduled Equal Weight strategy in the backtest.

At close $t$, each model forecasts the next 21 sessions’ average daily squared return, $y_t = (1/21)\sum_{j=1}^{21}r_{t+j}^2$. Both inputs and forecasts are expressed in decimal-return units. This target estimates a second moment under the zero-mean convention. It differs from the sample variance of a 21-day return series and from variance of a compounded 21-day return.

## Variance forecasting

- **Historical252** averages the most recent 252 squared returns through close $t$. It applies no mean subtraction or degrees-of-freedom correction.
- **EWMA** seeds its state with the average of the first 252 squared returns, then updates it with $v_{t+1}=0.94v_t+0.06r_t^2$. The forecast assumes a flat forward variance path.
- **GARCH(1,1)** fits a zero-mean Gaussian model on expanding history through each origin. It estimates using percentage returns, converts the 21 analytic daily forecasts back to decimal squared-return units, then averages them.
- **XGBoost-SquaredError-v2** fits one estimator per ETF at each origin, using expanding daily examples whose 21-session labels mature by the decision close. Its eight features are trailing mean squared returns over 5, 21, 63 and 252 sessions, current absolute return, current squared return, EWMA variance, and 21-session downside variance with gains contributing zero. The squared-error objective is fitted to realised variance times 10,000. Predictions are divided by 10,000 and must be finite and positive.

XGBoost v2 uses 100 CPU histogram trees, a 0.05 learning rate, minimum child weight 20, L2 regularisation 10, L1 regularisation 0.1, full row and column sampling, seed 42, and one thread. Mean validation QLIKE selects between depths 2 and 3 separately for each ETF. Back-transforming the fitted values in the earlier log-target study did not directly target the conditional arithmetic mean of variance, which motivated v2. In that earlier comparison, XGBoost’s test QLIKE was slightly lower than GARCH’s for TLT, with an uncertainty interval that included zero for the pairwise difference.

The 36 validation blocks span 2 January 2018 through 31 December 2020. The 68 test blocks span 4 January 2021 through 10 September 2026. Evaluation targets do not overlap within or across the two periods. Daily training labels can overlap, which makes chronological availability and serial dependence important. The forecasts use returns through each decision close and exclude the final incomplete target block.

QLIKE is $\log(f_t)+y_t/f_t$ for positive forecast $f_t$. This form can be negative, and lower is better on matched observations. The saved table also reports MSE, MAE and mean signed bias $f_t-y_t$. GARCH had the lowest test QLIKE for each ETF. The paired XGBoost-minus-GARCH QLIKE comparisons use Bartlett/Newey–West standard errors with three block lags as the primary specification, plus one- and six-lag sensitivity checks. The equal-ETF contrast is averaged within each date before estimation. The test family contains four ETF contrasts and their equal-ETF mean, with Bonferroni-adjusted p-values. None of the five primary test contrasts clears the 5% adjusted threshold. [Forecast scores](../results/forecasting/ml_v2_model_comparison.csv) · [Paired QLIKE uncertainty](../results/forecasting/ml_v2_qlike_uncertainty.csv)

## Portfolio construction

The trailing 252-session sample Pearson correlation matrix $C$ is shrunk to $0.9C+0.1I$. The same shrunk correlation is used for all four models at each origin. If $D$ is the diagonal matrix of the square roots of the model’s forecast variances, then $\Sigma=D(0.9C+0.1I)D$. Its entries have daily squared-return units. Using average variances and a fixed correlation is an approximation to averaging the underlying daily covariance paths.

Equal Weight holds 25% in each ETF at rebalancing. Inverse Historical Volatility uses the trailing 252-session sample standard deviations $s_i$ and sets $w_i=\min(0.4,k/s_i)$, choosing $k$ so weights sum to one. Each model-based portfolio minimises $w^\top\Sigma w$ subject to $\sum_iw_i=1$ and $0\leq w_i\leq0.4$. Production solves the convex quadratic problem with SciPy SLSQP, scaling by the largest variance and providing an analytic gradient. It verifies feasibility and a first-order suboptimality bound. The independent reference enumerates active constraint faces and checks all 416 saved optimiser cases.

Predicted annualised portfolio volatility is $\sqrt{252\,w^\top\Sigma w}$. Every strategy’s target is assessed under all four covariance models on the same origin. Variance contributions are $w_i(\Sigma w)_i$ and sum to total predicted variance. Desired target changes are separate from rebalancing turnover after holdings drift. [Frozen allocation protocol](../results/backtest/m4_portfolio_configuration.json)

## Backtest and uncertainty

The backtest starts with unit cash at the first forecast close. It trades at close $t+1$, after previous holdings earn that session’s return. The new positions first earn returns at $t+2$. ETF dollar holdings grow with their respective adjusted-close returns and drift between trades. The portfolio remains continuous across periods. Reported validation and test growth and drawdown rebase to wealth just before each subperiod.

For pretrade holdings $h$, pretrade wealth $W$, target weights $w$, cost rate $c$ and posttrade wealth $W'$, the fee-funding equation is $W' + c\sum_i|w_i W'-h_i| = W$. The cost rate applies to every dollar bought or sold, including the initial purchase. The primary rate is 0.001, with 0, 0.0005 and 0.002 as fixed sensitivities. The simulation marks holdings on 10 September 2026 and assumes no terminal liquidation.

Annualised growth is geometric compounded growth scaled to 252 sessions. Realised annualised volatility is the sample standard deviation of daily net returns times $\sqrt{252}$. Maximum drawdown is the most negative wealth-to-running-peak change, including starting wealth in the peak. The test also reports empirical daily loss VaR and exact fractional-tail expected shortfall. VaR selects the inverse empirical CDF order statistic, including when losses are tied.

The four prespecified net-volatility contrasts use 2,000 paired, noncircular moving-block bootstrap draws of 21 sessions with seed 42. Each draw uses the same resampled session sequence across strategies. The 95% pointwise and 98.75% per-contrast Bonferroni intervals are conditional on the simulated return paths. They exclude refitting and re-estimating the allocation rules. A fixed-target second-moment diagnostic matches the forecast window, while realised holding-interval diagnostics use the delayed execution schedule and drifting positions. [Frozen execution and evaluation protocol](../results/backtest/m5_backtest_configuration.json) · [Net-volatility intervals](../results/backtest/m5_volatility_uncertainty.csv)

## Extensions and verification

Milestone 6 evaluates historical windows, deterministic P&L shocks and covariance sensitivity. XGBoost v3 evaluates a separate forecasting specification. Their study designs and limitations are documented with the implementation. [Milestone 6](../research_extensions/milestone6/README.md) · [XGBoost v3](../research_extensions/xgboost_v3/README.md)

The independent reference scripts reconstruct forecast calculations, allocation optima, trading arithmetic and stress calculations. The historical records report 416 checked allocation optima, 52,416 daily backtest accounts, 209,664 ETF holding accounts and 34,029 stress-study scalar comparisons. The published aggregates and figures come from checksum-verified completed bundles. [Saved verification summaries](../results/verification/) · [Reproduction and historical audit requirements](reproduction.md)
