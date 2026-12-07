"""V3-only forecasting charts, separate from every earlier figure directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from .specification import ASSETS,MODEL,PHASES

FIGURES=('01_v3_spy_volatility.png','02_v3_qlike_differences.png','03_v3_candidate_scores.png','04_v3_feature_importance.png')
LABELS={'development':'Development (24 blocks; selected here)',
        'confirmation':'Later validation (12 blocks; fixed confirmation)',
        'test':'Historical test (68 blocks; previously inspected benchmark outcomes)'}


def figures(tables: dict,folder: Path,chosen: str):
    folder.mkdir(parents=True,exist_ok=True);sns.set_theme(style='whitegrid',context='paper',font_scale=1.05)
    def save(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=300,bbox_inches='tight');plt.close(fig)
    panel=tables['all_model_forecasts']
    fig,axes=plt.subplots(3,1,figsize=(13,11))
    for ax,phase in zip(axes,PHASES):
        sub=panel[(panel.phase==phase)&(panel.etf=='SPY')]
        observed=sub.drop_duplicates('forecast_date').sort_values('forecast_date')
        ax.plot(observed.horizon_end_date,np.sqrt(252*observed.realised_variance),color='black',linewidth=2,label='Realised squared-return proxy')
        for model in ['GARCH11','XGBoost-SquaredError-v2',MODEL]:
            g=sub[sub.model==model].sort_values('forecast_date')
            ax.plot(g.horizon_end_date,np.sqrt(252*g.predicted_variance),label=model,linewidth=1.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set(title=LABELS[phase],xlabel='21-session target end (forecast issued before start)',
            ylabel='Annualised volatility √(252 × daily variance)',ylim=(0,None));ax.legend(ncol=2,fontsize=9)
    fig.suptitle('SPY variance forecasts — unchanged features/targets, validation-selected shared V3 configuration')
    save(fig,FIGURES[0])
    ci=tables['qlike_uncertainty'];fig,axes=plt.subplots(3,2,figsize=(14,11))
    for row,phase in enumerate(PHASES):
        for col,comparator in enumerate(['XGBoost-SquaredError-v2','GARCH11']):
            ax=axes[row,col];g=ci[(ci.phase==phase)&(ci.comparator==comparator)].set_index('etf').loc[[*ASSETS,'EqualETFMean']]
            y=g.mean_difference.to_numpy();se=g.standard_error.to_numpy()
            ax.bar(range(5),y,color='steelblue',alpha=.8);ax.errorbar(range(5),y,yerr=1.959963984540054*se,fmt='none',ecolor='black',capsize=3)
            ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(5),[*ASSETS,'Equal mean'])
            ax.set(title=f'{phase.capitalize()} | V3 minus {comparator}',ylabel='Mean paired QLIKE difference (negative favours V3)')
    fig.suptitle('Paired forecast losses — unadjusted normal 95% HAC intervals; family adjustment in tables')
    save(fig,FIGURES[1])
    by_etf=tables['candidate_scores_by_etf'];aggregate=tables['candidate_scores'];fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,etf in zip(axes.flat,[*ASSETS,'EqualETFMean']):
        g=aggregate if etf=='EqualETFMean' else by_etf[by_etf.etf==etf]
        g=g.set_index('candidate').loc[list('ABCDEFGH')];reference=g.loc['A','qlike']
        if np.isfinite(reference):
            ax.bar(range(8),g.qlike-reference,color=['darkorange' if c==chosen else 'steelblue' for c in g.index])
            ax.set_ylabel('Development QLIKE minus A (lower is better)')
        else:
            ax.scatter(range(8),g.qlike,color='steelblue');ax.set_ylabel('Development QLIKE (A failed)')
        for i,c in enumerate(g.index):
            if not g.loc[c,'eligible']:ax.text(i,0,'failed',rotation=90,ha='center',color='firebrick')
        ax.axhline(0,color='black',linewidth=.7);ax.set_xticks(range(8),list('ABCDEFGH'));ax.set(title=etf,xlabel='Prespecified candidate')
    axes.flat[-1].axis('off');fig.suptitle(f'Early development only — all eight candidates; selected shared configuration {chosen} in orange')
    save(fig,FIGURES[2])
    importance=tables['feature_importance'];fig,axes=plt.subplots(2,2,figsize=(15,11))
    for ax,etf in zip(axes.flat,ASSETS):
        g=importance[importance.etf==etf].groupby(['phase','feature'],as_index=False).gain_importance.mean()
        sns.barplot(data=g,x='gain_importance',y='feature',hue='phase',hue_order=PHASES,errorbar=None,ax=ax)
        ax.set(title=etf,xlabel='Mean normalized split gain',ylabel='Unchanged feature');ax.legend(fontsize=8,title='Phase')
    fig.suptitle('Selected V3 feature importance — correlated predictors; noncausal post-fit descriptions')
    save(fig,FIGURES[3])
