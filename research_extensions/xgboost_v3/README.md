# XGBoost-Tuned-v3

This exploratory forecasting extension evaluates eight prespecified configurations with the same four ETFs, eight causal features and 21-session variance target as XGBoost v2. Each candidate shares its hyperparameters across ETFs, with one estimator fitted per ETF at each origin.

The first 24 original validation blocks are used for candidate selection. Selection minimises the equal-weight mean of the four ETF-level QLIKE scores. The last 12 validation blocks form a confirmation stage, followed by the same 68 test blocks used in the main study. The v2 benchmark previously used all 36 validation blocks for its own depth selection, and earlier test scores were already seen. [Development scores](../../results/xgboost_v3/v3_candidate_scores.csv) · [Frozen choice](../../results/xgboost_v3/v3_frozen_selection.json)

The chosen depth-2 candidate matches the existing v2 settings for SPY, TLT and GLD. VNQ is the only selected forecast series that changed. GARCH retained the lowest test QLIKE for each ETF in this comparison. The v3 analysis uses paired QLIKE intervals with three-lag HAC standard errors and familywise Bonferroni adjustments within each phase. The evidence did not establish a broad forecasting advantage. Portfolio results use the original v2 forecasts. [Model scores](../../results/xgboost_v3/v3_model_comparison.csv) · [Paired uncertainty](../../results/xgboost_v3/v3_qlike_uncertainty.csv)

Run this command from the original research workspace with the verified log-target archive and main study inputs.

```sh
python -m research_extensions.xgboost_v3
```

The command verifies and reuses a completed experiment. Historical reruns depend on the full verified archive and phase checkpoints. [Archival requirements](../../docs/reproduction.md#historical-verification-and-extensions)
