"""Allocation/risk illustrations; no realised investment-performance plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from .portfolio_math import ASSETS,MODELS,STRATEGIES

LABELS={'EqualWeight':'Equal weight','InverseHistoricalVolatility':'Inverse hist. vol.',
        'Historical252MinVariance':'Historical GMV','EWMAMinVariance':'EWMA GMV',
        'GARCHMinVariance':'GARCH GMV','XGBoostMinVariance':'XGBoost GMV'}


def portfolio_figures(tables: dict[str,pd.DataFrame],folder: Path) -> None:
    """Publication-quality, period-separated target allocation and forecast-risk panels."""
    folder.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style='whitegrid',context='paper',font_scale=1.1)
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/name,dpi=300,bbox_inches='tight');plt.close(fig)
    for strategy,name in [('GARCHMinVariance','14_m4_garch_target_weights.png'),
                          ('XGBoostMinVariance','15_m4_xgboost_target_weights.png')]:
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharey=True)
        for ax,period in zip(axes,['validation','test']):
            frame=tables['target_weights']
            frame=frame[(frame.strategy==strategy)&(frame.period==period)]
            wide=frame.pivot(index='forecast_date',columns='etf',values='weight').sort_index().loc[:,list(ASSETS)]
            ax.stackplot(wide.index,*wide.to_numpy().T,labels=ASSETS,alpha=.9)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set(title=period.capitalize(),xlabel='Forecast-origin close',ylabel='Target capital weight',ylim=(0,1))
            ax.legend(ncol=4,loc='upper left')
        fig.suptitle(f'{LABELS[strategy]} — target allocations, each ETF capped at 40%')
        save(fig,name)
    fig,axes=plt.subplots(4,2,figsize=(15,14))
    colors=dict(zip(STRATEGIES,sns.color_palette('tab10',6)))
    for row,model in enumerate(MODELS):
        for col,period in enumerate(['validation','test']):
            ax=axes[row,col]
            frame=tables['predicted_risk']
            for strategy in STRATEGIES:
                sub=frame[(frame.risk_model==model)&(frame.period==period)&(frame.strategy==strategy)].sort_values('forecast_date')
                ax.plot(sub.forecast_date,sub.annualised_volatility,label=LABELS[strategy],color=colors[strategy],
                        linestyle='--' if strategy in STRATEGIES[:2] else '-',linewidth=1.15)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set(title=f'{period.capitalize()} | risk covariance: {model}',xlabel='Forecast-origin close',
                   ylabel='Predicted annualised volatility',ylim=(0,None))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.025))
    fig.suptitle('All six target portfolios evaluated under each common risk model — forecasts, not realised performance',y=1.055)
    save(fig,'16_m4_predicted_portfolio_volatility.png')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    summary=tables['allocation_summary']
    for row,period in enumerate(['validation','test']):
        for col,metric in enumerate(['average_weight','weight_std']):
            wide=summary[summary.period==period].pivot(index='strategy',columns='etf',values=metric).loc[list(STRATEGIES),list(ASSETS)]
            wide.index=[LABELS[s] for s in wide.index]
            annotations=wide.map(lambda x:f'{x:.1%}')
            sns.heatmap(wide,annot=annotations,fmt='',cmap='Blues',vmin=0,
                        vmax=.4 if metric=='average_weight' else max(float(summary.weight_std.max()),.01),ax=axes[row,col],
                        cbar_kws={'label':'Capital-weight fraction'})
            axes[row,col].set(title=f'{period.capitalize()} — '+('mean target weights' if metric=='average_weight' else 'sample SD across origins'),
                             xlabel='ETF',ylabel='Target portfolio')
    fig.suptitle('Allocation levels and variability — descriptive target weights, not investment results')
    save(fig,'17_m4_allocation_summary.png')
