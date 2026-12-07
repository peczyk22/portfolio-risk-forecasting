"""Separate visual scales for observed crises, deterministic losses and model risk."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from portfolio_risk.portfolio_plots import LABELS
from .specification import ASSETS,EXPOSURES,STRATEGIES,MODELS,WINDOWS,SHOCKS,MULTIPLIERS,BLENDS

FIGURES=('01_m6_crisis_paths.png','02_m6_crisis_risk.png','03_m6_hypothetical_losses.png',
         '04_m6_shock_contributions.png','05_m6_covariance_volatility.png','06_m6_diversification.png')


def figures(tables,folder: Path):
    folder.mkdir(parents=True,exist_ok=True);sns.set_theme(style='whitegrid',context='paper',font_scale=1.05)
    colors=dict(zip(STRATEGIES,sns.color_palette('tab10',6)))
    def save(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=300,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for col,(scenario,definition) in enumerate(WINDOWS.items()):
        g=tables['crisis_paths'];g=g[g.scenario==scenario]
        for strategy in STRATEGIES:
            s=g[g.strategy==strategy].sort_values('date');reference=s.reference_close.iloc[0]
            axes[0,col].plot([reference,*s.date],[1,*s.window_normalised_wealth],label=LABELS[strategy],color=colors[strategy],linewidth=1.3)
            axes[1,col].plot([reference,*s.date],[0,*s.window_drawdown],label=LABELS[strategy],color=colors[strategy],linewidth=1.2)
        axes[0,col].set(title=f'{scenario}: {definition["name"]}',ylabel='Window wealth (pre-window close = 1)',xlabel='Saved M5 session close')
        axes[0,col].legend(fontsize=8,ncol=2)
        axes[1,col].yaxis.set_major_formatter(PercentFormatter(1));axes[1,col].set(ylabel='Window-rebased drawdown',xlabel='Saved M5 session close',ylim=(None,0))
    fig.suptitle('Retrospective crisis paths — exact original M5 net accounts, primary 10bp scenario')
    save(fig,FIGURES[0])
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for row,scenario in enumerate(WINDOWS):
        g=tables['historical_crisis_performance'];g=g[g.scenario==scenario].set_index('strategy').loc[list(STRATEGIES)]
        for col,metric,label,sign in [(0,'maximum_drawdown','Maximum window drawdown loss magnitude',-1),(1,'annualised_realised_volatility','Daily sample std × √252',1)]:
            ax=axes[row,col];ax.barh([LABELS[s] for s in STRATEGIES],sign*g[metric],color=[colors[s] for s in STRATEGIES]);ax.invert_yaxis()
            ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(title=scenario,xlabel=label)
    fig.suptitle('Historical observed crisis risk — drawdown and volatility answer different questions')
    save(fig,FIGURES[1])
    hypothetical=tables['hypothetical_shocks'];dates=sorted(hypothetical.snapshot_date.drop_duplicates().tolist())
    fig,axes=plt.subplots(1,3,figsize=(16,6),sharey=True)
    maximum=float(hypothetical.positive_loss_fraction.max()*100)
    for ax,date in zip(axes,dates):
        g=hypothetical[hypothetical.snapshot_date==date].pivot(index='strategy',columns='scenario',values='positive_loss_fraction').loc[list(STRATEGIES),list(SHOCKS)]*100
        g.index=[LABELS[s] for s in g.index]
        sns.heatmap(g,annot=True,fmt='.2f',vmin=0,vmax=maximum,cmap='Reds',ax=ax,cbar_kws={'label':'Hypothetical capital loss (%)'})
        ax.set(title=str(date.date()),xlabel='Fixed standalone one-session shock',ylabel='Actual M5 portfolio')
    fig.suptitle('Deterministic hypothetical losses from actual post-close holdings — no probabilities or trades')
    save(fig,FIGURES[2])
    contributions=tables['hypothetical_contributions'];asset_colors=dict(zip(EXPOSURES,sns.color_palette('Set2',5)))
    fig,axes=plt.subplots(3,3,figsize=(17,13))
    for row,date in enumerate(dates):
        for col,scenario in enumerate(SHOCKS):
            ax=axes[row,col];g=contributions[(contributions.snapshot_date==date)&(contributions.scenario==scenario)]
            wide=g.pivot(index='strategy',columns='etf',values='return_contribution').loc[list(STRATEGIES),list(EXPOSURES)]
            positive=np.zeros(6);negative=np.zeros(6)
            for etf in EXPOSURES:
                values=wide[etf].to_numpy();bottom=np.where(values>=0,positive,negative)
                ax.bar(range(6),values,bottom=bottom,color=asset_colors[etf],label=etf)
                positive+=np.maximum(values,0);negative+=np.minimum(values,0)
            ax.axhline(0,color='black',linewidth=.8);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xticks(range(6),[LABELS[s] for s in STRATEGIES],rotation=45,ha='right')
            ax.set(title=f'{str(date.date())} | {scenario}',ylabel='Signed contribution to portfolio return')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='upper center',bbox_to_anchor=(.5,1.015))
    fig.suptitle('Standalone shock P&L attribution — gains above zero offset losses; cash return is zero',y=1.04)
    save(fig,FIGURES[3])
    risk=tables['covariance_stress_risk'];order=[(m,a) for m in MULTIPLIERS for a in BLENDS]
    labels=[f'm={m:g}, a={a:g}' for m,a in order]
    vmin=float(risk.volatility_ratio.min());vmax=float(risk.volatility_ratio.max())
    fig,axes=plt.subplots(4,3,figsize=(20,17))
    for row,model in enumerate(MODELS):
        for col,date in enumerate(dates):
            ax=axes[row,col];g=risk[(risk.snapshot_date==date)&(risk.model==model)]
            wide=g.pivot(index='strategy',columns=['volatility_multiplier','correlation_blend'],values='volatility_ratio').loc[list(STRATEGIES),order]
            wide.columns=labels;wide.index=[LABELS[s] for s in wide.index]
            sns.heatmap(wide,annot=True,fmt='.2f',vmin=vmin,vmax=vmax,cmap='YlOrRd',ax=ax,cbar_kws={'label':'Portfolio volatility / same-model baseline'})
            ax.set(title=f'{str(date.date())} | {model}',xlabel='Volatility factor m; correlation blend a',ylabel='Actual portfolio')
            ax.tick_params(axis='x',rotation=55)
    fig.suptitle('Covariance-model sensitivity of unchanged actual holdings — risk ratios, not deterministic losses')
    save(fig,FIGURES[4])
    fig,axes=plt.subplots(1,3,figsize=(16,6),sharey=True)
    relevant=risk[(risk.volatility_multiplier==1)&(risk.correlation_blend==1)]
    limit=max(float(relevant.volatility_reduction_change.abs().max()*100),.01)
    for ax,date in zip(axes,dates):
        g=relevant[relevant.snapshot_date==date].pivot(index='strategy',columns='model',values='volatility_reduction_change').loc[list(STRATEGIES),list(MODELS)]*100
        g.index=[LABELS[s] for s in g.index]
        sns.heatmap(g,annot=True,fmt='.1f',center=0,vmin=-limit,vmax=limit,cmap='vlag',ax=ax,cbar_kws={'label':'Change in volatility-reduction benefit (pp)'})
        ax.set(title=str(date.date()),xlabel='Same covariance model before/after blend',ylabel='Actual portfolio');ax.tick_params(axis='x',rotation=55)
    fig.suptitle('Diversification change at m=1, a=1 — benefit = 1 − portfolio std / perfectly correlated bound')
    save(fig,FIGURES[5])
