"""Historical-prefix XGBoost fits and strictly development-only shared selection."""
import hashlib,json
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from portfolio_risk.ml_features import FEATURES,make_features,make_labels,eligible_training
from portfolio_risk.numerics import checked_arithmetic,require_finite
from portfolio_risk.forecast_evaluation import variance_losses
from .specification import MODEL,ASSETS,CANDIDATES
from .inputs import KEYS


def origin_training(returns: pd.Series,origin: pd.Timestamp):
    if origin not in returns.index:raise ValueError('Origin absent from return history.')
    prefix=returns.loc[:origin].copy()
    features=make_features(prefix);labels=make_labels(prefix)
    x,y,audit=eligible_training(features,labels,origin);current=features.loc[[origin]]
    require_finite(current,'V3 origin features')
    audit=dict(audit,origin=origin,history_observations=len(prefix),
               information_end=prefix.index[-1],latest_eligible_origin=prefix.index[-22],
               x_sha256=hashlib.sha256(x.to_csv().encode()).hexdigest(),
               y_sha256=hashlib.sha256(y.to_csv().encode()).hexdigest())
    if audit['last_training_origin']!=prefix.index[-22] or audit['last_training_label_end']!=origin:
        raise ValueError('V3 training-label maturity boundary differs from s+21 <= origin.')
    return x,y,current,audit


def fit_prediction(dataset,params: dict) -> tuple[float,dict,dict]:
    if params not in CANDIDATES.values():raise ValueError('Only the eight prespecified parameter dictionaries are permitted.')
    x,y,current,_=dataset
    if params.get('objective')!='reg:squarederror' or 'early_stopping_rounds' in params:
        raise ValueError('Require standard squared error and fixed tree count without early stopping.')
    with checked_arithmetic('V3 target scaling and prediction'):
        scaled=y*10000
        require_finite(scaled,'V3 scaled labels')
        if (scaled<=0).any():raise ValueError('V3 training labels must be strictly positive.')
        estimator=XGBRegressor(**params)
        estimator.fit(x,scaled)
        raw=float(estimator.predict(current)[0])
        if not np.isfinite(raw) or raw<=0:raise ValueError(f'V3 scaled prediction must be positive finite: {raw}')
        prediction=raw/10000
    if not np.isfinite(prediction) or prediction<=0:raise ValueError(f'V3 daily prediction must be positive finite: {prediction}')
    gain=dict(zip(FEATURES,estimator.feature_importances_.astype(float).tolist()))
    require_finite(list(gain.values()),'V3 feature gains')
    native=json.loads(estimator.get_booster().save_config())
    return prediction,gain,native


def forecast_phase(returns: pd.DataFrame,blocks: pd.DataFrame,candidates: tuple[str,...]):
    """Each ETF has a separate estimator. All candidates see the same historical prefix."""
    if not candidates or any(name not in CANDIDATES for name in candidates):raise ValueError('Unknown candidate.')
    rows=[];audits=[];importance=[];native={}
    for b in blocks.itertuples(index=False):
        for etf in ASSETS:
            dataset=origin_training(returns[etf],b.forecast_date)
            issued=[]
            for candidate in candidates:
                key=dict(period=b.period,phase=b.phase,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                         horizon_end_date=b.horizon_end_date,etf=etf,model=MODEL,candidate=candidate)
                try:
                    value,gains,config=fit_prediction(dataset,CANDIDATES[candidate])
                    result=dict(predicted_variance=value,status='ok',error='')
                    for feature,gain in gains.items():importance.append(dict(**key,feature=feature,gain_importance=gain))
                    native[f'{b.forecast_date.date()}/{etf}/{candidate}']=config
                except Exception as exc:
                    result=dict(predicted_variance=np.nan,status='failed',error=f'{type(exc).__name__}: {exc}')
                issued.append(dict(**key,**result))
                audits.append(dict(**key,**dataset[3],status=result['status'],error=result['error']))
            # Outcomes accessed only AFTER every candidate issued its prediction at this ETF/origin.
            future=returns[etf].iloc[b.first:b.stop].to_numpy()
            with checked_arithmetic('V3 realised target'):realised=float(np.mean(future**2))
            if len(future)!=21 or not np.isfinite(realised) or realised<0:raise ValueError('Invalid 21-session realised target.')
            for row in issued:rows.append(dict(**row,realised_variance=realised))
        print(f'{b.phase}: {b.forecast_date.date()} completed for {len(candidates)} candidate(s) × four ETFs.',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(audits),pd.DataFrame(importance),native


def candidate_scores(forecasts: pd.DataFrame,development: pd.DataFrame):
    """No confirmation/test inputs; every candidate needs every expected development row."""
    if set(development.phase)!={'development'} or len(development)!=24:
        raise ValueError('Selection schedule must be exactly the first 24 development blocks.')
    if (forecasts.empty or set(forecasts.phase)!={'development'} or set(forecasts.period)!={'validation'}
            or set(forecasts.candidate)!=set(CANDIDATES) or set(forecasts.model)!={MODEL}):
        raise ValueError('Candidate selection accepts only all eight development-validation candidates.')
    expected={(b.period,e,b.forecast_date,b.target_start_date,b.horizon_end_date,c)
              for b in development.itertuples(index=False) for e in ASSETS for c in CANDIDATES}
    keys=[*KEYS,'candidate']
    if forecasts[keys].isna().any().any() or forecasts.duplicated(keys).any() or len(forecasts)!=len(expected) or set(forecasts[keys].itertuples(index=False,name=None))!=expected:
        raise ValueError('Every candidate must retain all identical 24-block/four-ETF records, including failures.')
    if not set(forecasts.status).issubset({'ok','failed'}):raise ValueError('Unknown candidate forecast status.')
    if not np.isfinite(forecasts.realised_variance).all() or (forecasts.realised_variance<0).any():raise ValueError('Invalid development target.')
    if forecasts.groupby(KEYS,dropna=False).realised_variance.nunique().ne(1).any():raise ValueError('Candidates must have identical targets.')
    rows=[]
    for candidate in CANDIDATES:
        for etf in ASSETS:
            g=forecasts[(forecasts.candidate==candidate)&(forecasts.etf==etf)]
            failed=int(g.status.eq('failed').sum());valid=g.status.eq('ok')
            if not np.isfinite(g.loc[valid,'predicted_variance']).all() or (g.loc[valid,'predicted_variance']<=0).any():
                raise ValueError('Invalid forecasts must be explicitly failed, never scored or clipped.')
            losses=variance_losses(g.realised_variance.to_numpy(),g.predicted_variance.to_numpy()) if failed==0 else {k:np.nan for k in ['qlike','mse','mae','bias']}
            rows.append(dict(phase='development',candidate=candidate,etf=etf,blocks=24,failed_forecasts=failed,
                             eligible=failed==0,**losses))
    by_etf=pd.DataFrame(rows);aggregate=[]
    for candidate,params in CANDIDATES.items():
        g=by_etf[by_etf.candidate==candidate];eligible=bool(g.eligible.all())
        aggregate.append(dict(phase='development',candidate=candidate,eligible=eligible,failed_forecasts=int(g.failed_forecasts.sum()),
                              expected_forecasts=96,qlike=float(g.qlike.mean()) if eligible else np.nan,
                              n_estimators=params['n_estimators'],max_depth=params['max_depth']))
    return by_etf,pd.DataFrame(aggregate)


def select_shared(scores: pd.DataFrame) -> str:
    if (len(scores)!=8 or scores.candidate.duplicated().any() or set(scores.candidate)!=set(CANDIDATES)
            or set(scores.phase)!={'development'}):raise ValueError('Require all eight development-only candidate scores.')
    for row in scores.itertuples(index=False):
        if row.n_estimators!=CANDIDATES[row.candidate]['n_estimators'] or row.max_depth!=CANDIDATES[row.candidate]['max_depth']:
            raise ValueError('Candidate complexity differs from fixed definitions.')
    eligible=scores[scores.eligible]
    if eligible.empty or not np.isfinite(eligible.qlike).all():raise ValueError('No fully valid candidate to select.')
    return str(eligible.sort_values(['qlike','n_estimators','max_depth','candidate'],kind='stable').iloc[0].candidate)
