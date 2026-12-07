"""The five requested figures, with distinct units for each stress exercise."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from portfolio_risk.portfolio_plots import LABELS
from ..specification import STRATEGIES,MODELS,SHOCKS,MULTIPLIERS,BLENDS

FIGURES=('01_m6_2020_covid_wealth.png','02_m6_2022_inflation_wealth.png','03_m6_hypothetical_losses.png',
         '04_m6_covariance_stress.png','05_m6_diversification_breakdown.png')


def figures(tables,folder: Path):
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22,'axes.spines.top':False,'axes.spines.right':False})
    colors=dict(zip(STRATEGIES,plt.get_cmap('tab10').colors[:6]));styles=['-','--','-.',':','-','--']
    def save(fig,name):
        fig.savefig(folder/name,dpi=300,bbox_inches='tight');plt.close(fig)
    for scenario,name,title in [('H1',FIGURES[0],'2020 COVID-19 crisis: observed portfolio wealth'),
                                ('H2',FIGURES[1],'2022 inflation and interest-rate shock: observed portfolio wealth')]:
        fig,ax=plt.subplots(figsize=(12,6.5),layout='constrained')
        for i,strategy in enumerate(STRATEGIES):
            g=tables['crisis_paths'].query('scenario==@scenario and strategy==@strategy').sort_values('date')
            reference=g.reference_close.iloc[0]
            ax.plot([reference,*g.date],[1.,*g.window_normalised_wealth],label=LABELS[strategy],color=colors[strategy],linestyle=styles[i],linewidth=1.7)
        ax.set(title=title,xlabel='Original M5 session close',ylabel='Wealth / wealth immediately before window (initial = 1)')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'));ax.tick_params(axis='x',rotation=25)
        ax.legend(loc='best',ncol=2,framealpha=.95);fig.suptitle('Retrospective observed net paths · primary 10bp accounts · original trades and fees',fontsize=11)
        save(fig,name)
    shocks=tables['hypothetical_shocks'];dates=sorted(shocks.snapshot_date.drop_duplicates().tolist())
    fig,axes=plt.subplots(1,3,figsize=(17,6),layout='constrained',sharey=True)
    images=[];maximum=float(shocks.positive_loss_fraction.max()*100)
    for ax,date in zip(axes,dates):
        wide=shocks[shocks.snapshot_date==date].pivot(index='strategy',columns='scenario',values='positive_loss_fraction').loc[list(STRATEGIES),list(SHOCKS)]*100
        values=wide.to_numpy();im=ax.imshow(values,vmin=0,vmax=maximum,cmap='Reds',aspect='auto');images.append(im)
        ax.set_xticks(range(3),list(SHOCKS));ax.set_yticks(range(6),[LABELS[s] for s in STRATEGIES]);ax.set(title=str(date.date()),xlabel='Predefined next-session shock');ax.grid(False)
        for i in range(6):
            for j in range(3):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',color='white' if values[i,j]>.55*maximum else 'black')
    axes[0].set_ylabel('Actual post-close M5 holdings')
    fig.colorbar(images[0],ax=list(axes),label='Deterministic hypothetical capital loss (%)',shrink=.85)
    fig.suptitle('Hypothetical one-session losses · cash return zero · no trades, probabilities or new fees',fontsize=13)
    save(fig,FIGURES[2])
    risk=tables['covariance_stress_risk'];order=[(m,a) for m in MULTIPLIERS for a in BLENDS]
    fig,axes=plt.subplots(4,3,figsize=(21,17),layout='constrained',sharey=True)
    minimum=float(risk.annualised_volatility.min()*100);maximum=float(risk.annualised_volatility.max()*100)
    for row,model in enumerate(MODELS):
        for col,date in enumerate(dates):
            ax=axes[row,col];g=risk[(risk.snapshot_date==date)&(risk.model==model)]
            wide=g.pivot(index='strategy',columns=['volatility_multiplier','correlation_blend'],values='annualised_volatility').loc[list(STRATEGIES),order]*100
            values=wide.to_numpy();im=ax.imshow(values,vmin=minimum,vmax=maximum,cmap='YlOrRd',aspect='auto');ax.grid(False)
            ax.set_xticks(range(9),[f'{m:g} / {a:g}' for m,a in order],rotation=45,ha='right');ax.set_yticks(range(6),[LABELS[s] for s in STRATEGIES])
            ax.set(title=f'{str(date.date())} | {model}',xlabel='Volatility multiplier m / correlation blend a')
            for i in range(6):
                for j in range(9):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>.65*maximum else 'black')
    fig.colorbar(im,ax=list(axes.flat),label='Covariance-based annualised portfolio volatility (%)',shrink=.6)
    fig.suptitle('Predicted risk under the fixed covariance grid · identical actual holdings · volatility is not a loss',fontsize=15)
    save(fig,FIGURES[3])
    fig,axes=plt.subplots(4,3,figsize=(17,14),layout='constrained',sharex=True,sharey=True)
    relevant=risk[risk.volatility_multiplier==1]
    for row,model in enumerate(MODELS):
        for col,date in enumerate(dates):
            ax=axes[row,col]
            for i,strategy in enumerate(STRATEGIES):
                g=relevant[(relevant.snapshot_date==date)&(relevant.model==model)&(relevant.strategy==strategy)].sort_values('correlation_blend')
                ax.plot(g.correlation_blend,g.volatility_ratio,label=LABELS[strategy],color=colors[strategy],linestyle=styles[i],marker='o',markersize=3)
            ax.set(title=f'{str(date.date())} | {model}',xticks=BLENDS,xlabel='Blend toward equicorrelation 0.80 (a)',ylabel='Portfolio volatility / same-model baseline')
            ax.axhline(1,color='grey',linewidth=.7)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='outside lower center',fontsize=9)
    fig.suptitle('Diversification breakdown: correlation sensitivity at fixed ETF volatilities (m = 1)\nCovariance-based risk estimates of unchanged holdings; no realised or guaranteed loss',fontsize=14)
    save(fig,FIGURES[4])
