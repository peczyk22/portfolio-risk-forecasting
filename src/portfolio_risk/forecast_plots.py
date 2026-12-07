"""Forecast visualisations; annualised volatility is display-only, losses use variance."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from .forecast_evaluation import MODELS


def forecasting_figures(forecasts: pd.DataFrame, comparison: pd.DataFrame, folder: Path) -> None:
    """Keep validation/test panels separate and label timing and transformed units."""
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    if "SPY" in set(forecasts.etf):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        for ax, period in zip(axes, ["validation", "test"]):
            frame = forecasts[(forecasts.etf == "SPY") & (forecasts.period == period)]
            actual = frame.drop_duplicates("forecast_date").sort_values("horizon_end_date")
            ax.plot(actual.horizon_end_date, np.sqrt(252 * actual.realised_variance),
                    color="black", linewidth=2, label="Realised (next 21 sessions)")
            for model in MODELS:
                sub = frame[frame.model == model].sort_values("horizon_end_date")
                ax.plot(sub.horizon_end_date, np.sqrt(252 * sub.predicted_variance), label=model, alpha=.85)
            ax.set(title=f"SPY — {period}", xlabel="Target block end date (forecasts issued before block)",
                   ylabel="Annualised volatility: √(252 × daily variance)", ylim=(0, None))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(ncol=2)
        fig.suptitle("SPY out-of-sample volatility: disjoint 21-session blocks")
        fig.tight_layout()
        fig.savefig(folder / "06_spy_volatility_forecasts.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, period in enumerate(["validation", "test"]):
        for col, metric in enumerate(["qlike", "mae"]):
            ax = axes[row, col]
            frame = comparison[comparison.period == period].copy()
            plotted_metric = metric
            if metric == "qlike":
                baseline = frame[frame.model == "Historical252"].set_index("etf").qlike
                frame["qlike_difference"] = frame.qlike - frame.etf.map(baseline)
                plotted_metric = "qlike_difference"
                ax.axhline(0, color="black", linewidth=.8)
            sns.barplot(data=frame, x="etf", y=plotted_metric, hue="model", hue_order=MODELS,
                        errorbar=None, ax=ax)
            ax.set(title=f"{period.capitalize()}: {metric.upper()} (lower is better)",
                   xlabel="ETF", ylabel="QLIKE difference vs Historical252" if metric == "qlike" else "Mean absolute variance error (decimal²)")
            ax.legend(title="Model", fontsize=8)
    fig.suptitle("Forecast losses across ETFs — identical blocks within each period")
    fig.tight_layout()
    fig.savefig(folder / "07_forecast_errors_by_etf.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
