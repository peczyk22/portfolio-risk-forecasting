"""Save consistently styled descriptive figures with explicit units."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns
from .risk import rolling_volatility, drawdown, historical_var_es


def make_figures(prices: pd.DataFrame, returns: pd.DataFrame,
                 portfolio: pd.Series, folder: Path) -> None:
    """Render the five milestone figures as 300 dpi PNG files."""
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

    def save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(folder / name, dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    (prices / prices.iloc[0] * 100).plot(ax=ax, linewidth=1.2)
    ax.set(title="Adjusted ETF prices: historical growth", xlabel="Date",
           ylabel="Adjusted price index (first observation = 100)")
    ax.legend(ncol=5, loc="upper left")
    save(fig, "01_normalised_prices.png")

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(returns.corr(), vmin=-1, vmax=1, center=0, cmap="vlag",
                annot=True, fmt=".2f", square=True, ax=ax,
                cbar_kws={"label": "Pearson correlation (unitless)"})
    ax.set_title("Daily ETF return correlations — full historical sample")
    save(fig, "02_correlation.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    rolling_volatility(returns[["SPY", "TLT", "GLD", "VNQ"]]).plot(ax=ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Trailing 21-day volatility — historical estimates",
           xlabel="Window end date", ylabel="Annualised volatility (252 days)", ylim=(0, None))
    save(fig, "03_rolling_volatility.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    dd = drawdown(portfolio)
    ax.fill_between(dd.index, dd, 0, alpha=.5, label="Daily constant-weight portfolio")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Equal-weight portfolio historical drawdown", xlabel="Date",
           ylabel="Change from running wealth peak", ylim=(None, 0))
    ax.legend()
    save(fig, "04_portfolio_drawdown.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    losses = -portfolio
    ax.hist(losses, bins=100, density=True, alpha=.65, label="Observed daily losses")
    var, es = historical_var_es(portfolio, .95)
    ax.axvline(var, color="darkorange", linestyle="--", label=f"95% loss VaR: {var:.2%}")
    ax.axvline(es, color="firebrick", linestyle=":", label=f"95% loss ES: {es:.2%}")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Equal-weight portfolio: historical daily loss distribution",
           xlabel="Daily loss L = −r (negative = gain)", ylabel="Probability density (per unit loss)")
    ax.legend()
    save(fig, "05_portfolio_losses.png")
