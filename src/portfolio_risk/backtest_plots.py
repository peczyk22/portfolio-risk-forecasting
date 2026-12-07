"""Historical proxy performance figures with separated periods and explicit costs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from .portfolio_plots import LABELS
from .portfolio_math import STRATEGIES
from .backtesting import FIGURES


def backtest_figures(tables: dict[str,pd.DataFrame],folder: Path) -> None:
    folder.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style='whitegrid',context='paper',font_scale=1.1)
    colors=dict(zip(STRATEGIES,sns.color_palette('tab10',6)))
    paths=tables['period_paths'];summary=tables['performance_summary']
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/name,dpi=300,bbox_inches='tight');plt.close(fig)
    def wealth_line(ax,period,strategy,bps,**kwargs):
        s=paths[(paths.period==period)&(paths.strategy==strategy)&(paths.cost_bps==bps)].sort_values('date')
        # Include subperiod initial capital explicitly before the first daily return.
        from .panel_validation import market_sessions
        dates=market_sessions();initial=dates[dates.get_loc(s.date.iloc[0])-1]
        ax.plot(pd.DatetimeIndex([initial,*s.date]),np.r_[1,s.subperiod_wealth],**kwargs)
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,period in zip(axes,['validation','test']):
        for strategy in STRATEGIES:wealth_line(ax,period,strategy,10,color=colors[strategy],label=LABELS[strategy],linewidth=1.4)
        ax.set(title=period.capitalize(),xlabel='Session close',ylabel='Subperiod wealth (initial = 1)')
        ax.legend(ncol=3,fontsize=9)
    fig.suptitle('Historical adjusted-close proxy wealth — primary 10bp per ETF dollar bought or sold')
    save(fig,FIGURES[0])
    for metric,name,title,ylabel,sign in [
        ('annualised_volatility',FIGURES[1],'Realised sample annualised net volatility','Annualised daily std × √252',1),
        ('maximum_drawdown',FIGURES[2],'Maximum net drawdown magnitude','Loss from subperiod running peak',-1)]:
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for ax,period in zip(axes,['validation','test']):
            s=summary[(summary.period==period)&(summary.cost_bps==10)].set_index('strategy').loc[list(STRATEGIES)]
            ax.barh([LABELS[x] for x in STRATEGIES],sign*s[metric],color=[colors[x] for x in STRATEGIES])
            ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.set(title=period.capitalize(),xlabel=ylabel)
        fig.suptitle(title+' — primary 10bp scenario')
        save(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for ax,period in zip(axes,['validation','test']):
        y=np.arange(6);width=.18
        for offset,bps,color in zip([-.27,-.09,.09,.27],[0,5,10,20],sns.color_palette('Blues',4)):
            s=summary[(summary.period==period)&(summary.cost_bps==bps)].set_index('strategy').loc[list(STRATEGIES)]
            ax.barh(y+offset,s.total_return,height=width,label='Gross (0bp)' if bps==0 else f'Net ({bps}bp)',color=color)
        ax.set_yticks(y,[LABELS[s] for s in STRATEGIES]);ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(title=period.capitalize(),xlabel='Subperiod total compounded return')
        ax.legend()
    fig.suptitle('Gross versus net cumulative performance — prespecified illustrative cost scenarios')
    save(fig,FIGURES[3])
    fig,axes=plt.subplots(2,2,figsize=(14,10))
    for row,period in enumerate(['validation','test']):
        s=summary[(summary.period==period)&(summary.cost_bps==10)].set_index('strategy').loc[list(STRATEGIES)]
        for col,metric,label in [(0,'two_sided_turnover','Σ (ETF purchases + sales) / pretrade wealth'),
                                 (1,'fees_over_subperiod_initial_wealth','Total fees / subperiod initial wealth')]:
            ax=axes[row,col]
            ax.barh([LABELS[x] for x in STRATEGIES],s[metric],color=[colors[x] for x in STRATEGIES]);ax.invert_yaxis()
            ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(title=period.capitalize(),xlabel=label)
    fig.suptitle('Executed ETF notional and transaction costs — 10bp scenario, initial purchases included')
    save(fig,FIGURES[4])
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for col,period in enumerate(['validation','test']):
        for strategy in ['GARCHMinVariance','XGBoostMinVariance']:
            wealth_line(axes[0,col],period,strategy,10,color=colors[strategy],label=LABELS[strategy],linewidth=1.6)
            sub=paths[(paths.period==period)&(paths.strategy==strategy)&(paths.cost_bps==10)].sort_values('date')
            axes[1,col].plot(sub.date,sub.subperiod_drawdown,label=LABELS[strategy],color=colors[strategy],linewidth=1.3)
        axes[0,col].set(title=period.capitalize(),xlabel='Session close',ylabel='Subperiod wealth (initial = 1)');axes[0,col].legend()
        axes[1,col].yaxis.set_major_formatter(PercentFormatter(1));axes[1,col].set(xlabel='Session close',ylabel='Subperiod drawdown',ylim=(None,0));axes[1,col].legend()
    fig.suptitle('GARCH and corrected XGBoost portfolios — historical proxy wealth/drawdowns, 10bp scenario')
    save(fig,FIGURES[5])
