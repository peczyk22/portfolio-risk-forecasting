"""Milestone 3 figures; importance describes model splits, never causal effects."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns


def ml_figures(forecasts: pd.DataFrame, comparison: pd.DataFrame,
               importance: pd.DataFrame, folder: Path) -> None:
    """Save three clearly separated M3 charts without replacing baseline figures."""
    folder.mkdir(parents=True,exist_ok=True)
    revised="XGBoost-SquaredError-v2" in set(forecasts.model)
    ml_name="XGBoost-SquaredError-v2" if revised else "XGBoost"
    filenames=(["11_ml_v2_spy_volatility.png","12_ml_v2_model_performance.png","13_ml_v2_feature_importance.png"]
               if revised else ["08_ml_spy_volatility.png","09_ml_model_performance.png","10_ml_feature_importance.png"])
    sns.set_theme(style="whitegrid",context="paper",font_scale=1.1)
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,period in zip(axes,["validation","test"]):
        frame=forecasts[(forecasts.etf=="SPY")&(forecasts.period==period)]
        actual=frame.drop_duplicates("forecast_date").sort_values("horizon_end_date")
        ax.plot(actual.horizon_end_date,np.sqrt(252*actual.realised_variance),color="black",linewidth=2,label="Realised proxy")
        for model in ["Historical252","EWMA094","GARCH11",ml_name]:
            sub=frame[frame.model==model].sort_values("horizon_end_date")
            ax.plot(sub.horizon_end_date,np.sqrt(252*sub.predicted_variance),label=model,alpha=.85)
        ax.set(title=f"SPY — {period}",xlabel="Target block end date (forecast issued before block)",
               ylabel="Annualised volatility √(252 × daily variance)",ylim=(0,None))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=3)
    fig.suptitle("Four-model variance forecasts: SPY, disjoint 21-session blocks")
    fig.tight_layout();fig.savefig(folder/filenames[0],dpi=300,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,period in zip(axes,["validation","test"]):
        frame=comparison[comparison.period==period].copy()
        baseline=frame[frame.model=="GARCH11"].set_index("etf").qlike
        frame["difference"]=frame.qlike-frame.etf.map(baseline)
        sns.barplot(data=frame,x="etf",y="difference",hue="model",errorbar=None,ax=ax)
        ax.axhline(0,color="black",linewidth=.8)
        ax.set(title=period.capitalize(),xlabel="ETF",ylabel="Mean QLIKE difference vs GARCH (lower is better)")
        ax.legend(fontsize=8)
    fig.suptitle("Model comparison — descriptive differences, no significance implied")
    fig.tight_layout();fig.savefig(folder/filenames[1],dpi=300,bbox_inches="tight");plt.close(fig)
    # Use selected validation fits only: test-period importance cannot guide selection.
    gains=importance[importance.period=="validation"].groupby(["etf","feature"],as_index=False).gain_importance.mean()
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(etf,group) in zip(axes.flat,gains.groupby("etf")):
        sns.barplot(data=group.sort_values("gain_importance"),x="gain_importance",y="feature",ax=ax,color="steelblue")
        ax.set(title=etf,xlabel="Mean normalized split gain (selected validation fits)",ylabel="Feature")
    fig.suptitle("XGBoost feature importance — predictive association, not causal evidence")
    fig.tight_layout();fig.savefig(folder/filenames[2],dpi=300,bbox_inches="tight");plt.close(fig)
