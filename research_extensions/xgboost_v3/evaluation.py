"""Five-model matched forecasts and prespecified descriptive/HAC comparisons."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from portfolio_risk.forecast_evaluation import variance_losses
from portfolio_risk.ml_statistics import hac_mean_interval
from portfolio_risk.numerics import checked_arithmetic,require_finite
from .inputs import validate_complete,KEYS,FORECAST_COLUMNS
from .specification import MODEL,MODELS,ASSETS,PHASES


def matched_panel(baseline: pd.DataFrame,selected: pd.DataFrame,blocks: pd.DataFrame,sessions: pd.DatetimeIndex):
    if (set(selected.model)!={MODEL} or 'status' not in selected or not selected.status.eq('ok').all()
            or selected.candidate.nunique()!=1):raise ValueError('Require one frozen shared candidate and no failed selected predictions.')
    panel=pd.concat([baseline[FORECAST_COLUMNS+['phase']],selected[FORECAST_COLUMNS+['phase']]],ignore_index=True)
    return validate_complete(panel,blocks,MODELS,sessions)


def metrics(g):
    y=g.realised_variance.to_numpy();f=g.predicted_variance.to_numpy()
    return dict(blocks=len(g),mean_predicted_daily_variance=float(f.mean()),mean_realised_daily_variance=float(y.mean()),
                realised_to_predicted_ratio=float(y.mean()/f.mean()),**variance_losses(y,f))


def comparisons(panel: pd.DataFrame):
    rows=[]
    for (phase,etf,model),g in panel.groupby(['phase','etf','model'],sort=False):
        rows.append(dict(phase=phase,etf=etf,model=model,**metrics(g)))
    by_etf=pd.DataFrame(rows);cross=[]
    for (phase,model),g in by_etf.groupby(['phase','model'],sort=False):
        if len(g)!=4 or set(g.etf)!=set(ASSETS) or g.blocks.nunique()!=1:raise ValueError('Equal-ETF averages require identical complete blocks.')
        cross.append(dict(phase=phase,etf='EqualETFMean',model=model,blocks=int(g.blocks.iloc[0]),
                          mean_predicted_daily_variance=float(g.mean_predicted_daily_variance.mean()),
                          mean_realised_daily_variance=float(g.mean_realised_daily_variance.mean()),
                          realised_to_predicted_ratio=float(g.mean_realised_daily_variance.mean()/g.mean_predicted_daily_variance.mean()),
                          **{name:float(g[name].mean()) for name in ['qlike','mse','mae','bias']}))
    return by_etf,pd.DataFrame(cross)


def paired_inference(panel: pd.DataFrame):
    rows=[];intervals=[]
    for comparator in ['XGBoost-SquaredError-v2','GARCH11']:
        sub=panel[panel.model.isin([MODEL,comparator])].copy()
        with checked_arithmetic('V3 paired QLIKE'):
            sub['loss']=np.log(sub.predicted_variance)+sub.realised_variance/sub.predicted_variance
        require_finite(sub.loss,'V3 paired losses')
        keys=['phase',*KEYS]
        wide=sub.pivot(index=keys,columns='model',values='loss').reset_index()
        if wide[[MODEL,comparator]].isna().any().any():raise ValueError('Missing paired model loss.')
        wide['qlike_difference']=wide[MODEL]-wide[comparator]
        wide['comparator']=comparator
        rows.append(wide[['phase',*KEYS,'comparator','qlike_difference']])
        for phase in PHASES:
            g=wide[wide.phase==phase]
            vectors={etf:g[g.etf==etf].sort_values('forecast_date').qlike_difference.to_numpy() for etf in ASSETS}
            aligned=g.pivot(index='forecast_date',columns='etf',values='qlike_difference').sort_index().loc[:,list(ASSETS)]
            if aligned.isna().any().any():raise ValueError('Equal-ETF HAC must preserve within-block pairing.')
            vectors['EqualETFMean']=aligned.mean(axis=1).to_numpy()
            for etf,d in vectors.items():
                result=hac_mean_interval(d,lags=3)
                critical=float(norm.ppf(1-.05/(2*10)))
                se=result['standard_error'];mean=result['mean_difference'];p=result['p_value_approx']
                intervals.append(dict(phase=phase,etf=etf,comparator=comparator,**result,
                                      p_value_defined=bool(np.isfinite(p)),family_size=10,
                                      p_value_bonferroni=min(10*p,1.) if np.isfinite(p) else np.nan,
                                      family_ci_level=.995,family_ci_lower=mean-critical*se,family_ci_upper=mean+critical*se,
                                      interpretation='development post-selection descriptive' if phase=='development' else 'exploratory historical comparison'))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(intervals)


def regime_comparisons(panel: pd.DataFrame):
    """Fixed ex-post 20% realised-volatility grouping: never passed to selection."""
    frame=panel.copy()
    frame['regime']=np.where(np.sqrt(252*frame.realised_variance)>=.20,'high_ge_20pct','low_lt_20pct')
    rows=[]
    for phase in PHASES:
        for etf in ASSETS:
            for model in MODELS:
                for regime in ['low_lt_20pct','high_ge_20pct']:
                    g=frame[(frame.phase==phase)&(frame.etf==etf)&(frame.model==model)&(frame.regime==regime)]
                    result=metrics(g) if len(g) else dict(blocks=0,**{n:np.nan for n in ['mean_predicted_daily_variance','mean_realised_daily_variance','realised_to_predicted_ratio','qlike','mse','mae','bias']})
                    rows.append(dict(phase=phase,etf=etf,model=model,regime=regime,scored=bool(len(g)),**result))
    return pd.DataFrame(rows)
