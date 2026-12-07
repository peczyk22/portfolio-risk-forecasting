"""Verified saved holdings, accounting and M4 matrices; no simulation or refitting."""
from io import BytesIO,StringIO
from pathlib import Path
import csv,hashlib,json
import numpy as np
import pandas as pd
from portfolio_risk.publication import verify_run,sha256,source_identity
from portfolio_risk.backtest_inputs import load_backtest_inputs
from portfolio_risk.panel_validation import market_sessions
from portfolio_risk.portfolio_inputs import read_exante_forecasts
from portfolio_risk.portfolio_math import matrix_diagnostics
from research_extensions.xgboost_v3.specification import code_identity as v3_code_identity
from .specification import ASSETS,STRATEGIES,MODELS,SNAPSHOT_RULES

KEYS=['strategy','cost_bps','date']
MONEY=['beginning_wealth','wealth_after_market','ending_wealth','beginning_cash','pretrade_cash','ending_cash',
       'transaction_cost','purchases','sales','traded_notional','two_sided_turnover','half_notional_turnover']
HNUM=['beginning_holding','beginning_weight','asset_return','pretrade_holding','pretrade_weight','target_weight',
      'posttrade_holding','posttrade_weight','traded_dollars','purchase_dollars','sale_dollars']


def close(a,b,name,rtol=2e-12,atol=2e-14):
    if not np.allclose(a,b,rtol=rtol,atol=atol):raise ValueError('Saved M5 accounting mismatch: '+name)


def label_dates(values,name):
    dates=pd.DatetimeIndex(values)
    if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):raise ValueError(name+' must be complete normalized session labels.')


def validate_accounting(daily,holdings,returns,targets,dates,costs=(0,5,10,20),strategies=STRATEGIES):
    """Validate every saved account by identities, without generating alternative trades."""
    required=[*KEYS,'period',*MONEY,'gross_return','net_return','rebalance','executed_target_origin','return_target_origin','active_target_origin']
    if (daily.empty or not set(required).issubset(daily) or not set([*KEYS,'etf',*HNUM]).issubset(holdings)
            or daily[KEYS].isna().any().any() or holdings[[*KEYS,'etf']].isna().any().any()
            or daily.duplicated(KEYS).any() or holdings.duplicated([*KEYS,'etf']).any()):
        raise ValueError('Incomplete or duplicate saved M5 account/holding keys.')
    label_dates(daily.date,'M5 dates');label_dates(holdings.date,'M5 holding dates')
    calendar=market_sessions();expected_dates=calendar[(calendar>=dates[0])&(calendar<=dates[-1])]
    if not pd.DatetimeIndex(dates).equals(expected_dates):raise ValueError('Accounting horizon must contain every XNYS session.')
    if (set(daily.strategy)!=set(strategies) or set(daily.cost_bps)!=set(costs)
            or set(holdings.etf)!=set(ASSETS) or list(returns.columns)!=list(ASSETS)):
        raise ValueError('Saved accounting strategy/cost/ETF universe differs.')
    expected={(s,c,date) for s in strategies for c in costs for date in dates}
    if len(daily)!=len(expected) or set(daily[KEYS].itertuples(index=False,name=None))!=expected:
        raise ValueError('Missing or unexpected M5 daily sessions/strategies/cost scenarios.')
    d=daily.sort_values(KEYS).reset_index(drop=True)
    if len(holdings)!=4*len(d):raise ValueError('Every saved day requires four complete ETF holdings.')
    expected_index=pd.MultiIndex.from_arrays([d.strategy.repeat(4),d.cost_bps.repeat(4),d.date.repeat(4),np.tile(ASSETS,len(d))],names=[*KEYS,'etf'])
    h=holdings.set_index([*KEYS,'etf']).reindex(expected_index)
    numeric=[*MONEY,'gross_return','net_return']
    if (not all(pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]) for c in numeric)
            or not all(pd.api.types.is_numeric_dtype(h[c]) and not pd.api.types.is_bool_dtype(h[c]) for c in HNUM)
            or not np.isfinite(d[numeric].to_numpy()).all() or not np.isfinite(h[HNUM].to_numpy()).all()):
        raise ValueError('Saved accounts and holdings must be complete finite numeric quantities.')
    if (d[MONEY].lt(0).any().any() or d[['beginning_wealth','wealth_after_market','ending_wealth']].le(0).any().any()
            or h[['beginning_holding','pretrade_holding','posttrade_holding','beginning_weight','pretrade_weight','posttrade_weight']].lt(0).any().any()
            or h.asset_return.le(-1).any() or not pd.api.types.is_bool_dtype(d.rebalance)):
        raise ValueError('Invalid capital, returns, weights or rebalance flags in M5 ledger.')
    arrays={c:h[c].to_numpy().reshape(-1,4) for c in HNUM}
    r=returns.reindex(pd.DatetimeIndex(d.date)).to_numpy()
    if not np.isfinite(r).all():raise ValueError('Missing canonical market returns for M5 sessions.')
    close(arrays['asset_return'],r,'market returns',rtol=0,atol=0)
    before=arrays['beginning_holding'];pre=arrays['pretrade_holding'];post=arrays['posttrade_holding'];delta=arrays['traded_dollars']
    close(before.sum(1)+d.beginning_cash,d.beginning_wealth,'beginning holdings/cash')
    close(pre,before*(1+r),'mark to market');close(pre.sum(1)+d.pretrade_cash,d.wealth_after_market,'pretrade wealth')
    close(post.sum(1)+d.ending_cash,d.ending_wealth,'posttrade wealth')
    close(arrays['beginning_weight'],before/d.beginning_wealth.to_numpy()[:,None],'beginning weights')
    close(arrays['pretrade_weight'],pre/d.wealth_after_market.to_numpy()[:,None],'pretrade weights')
    close(arrays['posttrade_weight'],post/d.ending_wealth.to_numpy()[:,None],'posttrade weights')
    close(np.sum(arrays['beginning_weight']*r,axis=1),d.gross_return,'gross returns')
    close(d.ending_wealth/d.beginning_wealth-1,d.net_return,'net returns')
    close(d.wealth_after_market,d.beginning_wealth*(1+d.gross_return),'gross wealth')
    close(post-pre,delta,'signed trades');close(np.maximum(delta,0),arrays['purchase_dollars'],'purchases')
    close(np.maximum(-delta,0),arrays['sale_dollars'],'sales')
    close(arrays['purchase_dollars'].sum(1),d.purchases,'total purchases');close(arrays['sale_dollars'].sum(1),d.sales,'total sales')
    close(d.purchases+d.sales,d.traded_notional,'buy plus sell notional')
    close(d.transaction_cost,d.cost_bps/10000*d.traded_notional,'fees on full notional')
    close(d.ending_wealth+d.transaction_cost,d.wealth_after_market,'self-financing wealth')
    close(d.pretrade_cash+d.sales-d.purchases-d.transaction_cost,d.ending_cash,'cash funding')
    close(d.traded_notional/d.wealth_after_market,d.two_sided_turnover,'executed turnover')
    close(d.half_notional_turnover*2,d.two_sided_turnover,'half notional convention')
    group_start=d.strategy.ne(d.strategy.shift())|d.cost_bps.ne(d.cost_bps.shift())
    previous_post=np.roll(post,1,axis=0);previous_post[group_start]=0.
    previous_cash=d.ending_cash.shift().to_numpy();previous_cash[group_start]=1.
    previous_wealth=d.ending_wealth.shift().to_numpy();previous_wealth[group_start]=1.
    close(before,previous_post,'continuous holdings');close(d.beginning_cash,previous_cash,'continuous cash');close(d.pretrade_cash,d.beginning_cash,'cash return zero')
    close(d.beginning_wealth,previous_wealth,'continuous wealth, including year boundary')
    expected_period=np.where(d.date<pd.Timestamp('2021-01-01'),'validation','test')
    if not np.array_equal(d.period,expected_period):raise ValueError('M5 period labels differ from return dates.')
    target_matrix=targets.pivot(index=['strategy','forecast_date'],columns='etf',values='weight').loc[:,list(ASSETS)]
    if (not np.isfinite(target_matrix.to_numpy()).all() or (target_matrix<0).any().any()
            or (target_matrix>.4+1e-9).any().any() or not np.allclose(target_matrix.sum(axis=1),1,rtol=0,atol=1e-12)):
        raise ValueError('Invalid original target instructions.')
    instructions=[]
    for strategy,origin in target_matrix.index:
        execution=calendar[calendar.get_loc(origin)+1]
        if execution not in dates:raise ValueError('Target execution outside accounting horizon.')
        instructions.append(dict(strategy=strategy,date=execution,expected_origin=origin))
    expected_origins=d[['strategy','date']].merge(pd.DataFrame(instructions),on=['strategy','date'],how='left',validate='many_to_one').expected_origin
    event=expected_origins.notna()
    if not np.array_equal(d.rebalance,event):raise ValueError('M5 execution dates differ from next-session-close schedule.')
    equal_dates=lambda a,b:bool(((a==b)|(pd.isna(a)&pd.isna(b))).all())
    if not equal_dates(d.executed_target_origin,expected_origins):raise ValueError('Incorrect executed target origin.')
    active=expected_origins.groupby([d.strategy,d.cost_bps]).ffill()
    if not equal_dates(d.active_target_origin,active):raise ValueError('Unexpected or future active target origin.')
    earning=active.shift();earning[group_start]=pd.NaT
    if not equal_dates(d.return_target_origin,earning):raise ValueError('New target earned a return before delayed execution.')
    active_targets=target_matrix.reindex(pd.MultiIndex.from_arrays([d.strategy,active],names=['strategy','forecast_date'])).to_numpy()
    close(arrays['target_weight'],active_targets,'saved last executed intended target')
    close(arrays['posttrade_weight'][event],active_targets[event],'posttrade target weights')
    close(delta[~event],0,'no unscheduled trades');close(d.transaction_cost[~event],0,'no unscheduled fees')
    return dict(verified_daily_accounts=len(d),verified_etf_holding_accounts=len(h),cost_scenarios=list(costs),
                paths=len(strategies)*len(costs),sessions=len(dates),method='identities on saved paths only, no trade resimulation')


def snapshot_dates(origins,daily_dates):
    dates=pd.DatetimeIndex(origins).drop_duplicates().sort_values();label_dates(dates,'M4 origins')
    selected={}
    for threshold in SNAPSHOT_RULES:
        candidates=dates[dates>=pd.Timestamp(threshold)]
        if candidates.empty:raise ValueError('No M4 origin on/after snapshot threshold '+threshold)
        chosen=candidates[0]
        if chosen not in pd.DatetimeIndex(daily_dates):raise ValueError('Snapshot absent from M5 daily accounting.')
        selected[threshold]=chosen
    return selected


def canonical_csv(bundle,record,name,date_columns=()):
    content=(bundle/name).read_bytes()
    if hashlib.sha256(content).hexdigest()!=record['artifacts'].get(name):raise ValueError('Canonical bytes changed before parsing: '+name)
    header=next(csv.reader(StringIO(content.decode('utf-8-sig'))),[])
    if not header or len(header)!=len(set(header)):raise ValueError('Missing or duplicate canonical CSV headers.')
    return pd.read_csv(BytesIO(content),parse_dates=list(date_columns),float_precision='round_trip')


def load_inputs(root: Path):
    returns,targets,predicted,lineage=load_backtest_inputs(root)
    bundles={};records={}
    for name in ['milestone1','milestone2','milestone3_v2','milestone4','milestone5']:
        bundles[name],records[name]=verify_run(root,name)
    m5=bundles['milestone5'];manifest=json.loads((m5/'reports/m5_experiment.json').read_text())
    frozen=root/'reports/decisions/m5_backtest_configuration.json'
    if (sha256(frozen)!=frozen.with_suffix('.sha256').read_text().strip()
            or frozen.read_bytes()!=(m5/'reports/m5_backtest_configuration.json').read_bytes()
            or sha256(frozen)!=manifest['frozen_configuration_sha256']
            or json.loads(frozen.read_text())['source_identity']!=source_identity()
            or json.loads(frozen.read_text())['specification']['input_provenance']!=lineage
            or any(manifest.get(k)!=v for k,v in lineage.items())):raise ValueError('M5 frozen source/input integrity mismatch.')
    v3=root/'research_extensions/xgboost_v3/experiment';v3_bindings={}
    for pipeline in ['v3_development','v3_confirmation','v3_test','XGBoost-Tuned-v3']:
        b,r=verify_run(v3,pipeline);v3_bindings[pipeline]=sha256(b/'completion.json')
    for name in ['v3_protocol','v3_frozen_selection']:
        path=v3/f'reports/decisions/{name}.json'
        if (sha256(path)!=path.with_suffix('.sha256').read_text().strip() or path.read_bytes()!=(b/f'reports/{name}.json').read_bytes()
                or json.loads(path.read_text())['specification']['code']!=v3_code_identity()):raise ValueError('Preserved V3 integrity mismatch.')
    archive=root/'research_archive/log_target_v1_2026-10-30';am=json.loads((archive/'archive_manifest.json').read_text())
    for name,digest in am['sha256'].items():
        if sha256(archive/name)!=digest:raise ValueError('Original v1 archive changed: '+name)
        if name.startswith('reports/ml_') or name.startswith('reports/figures/') and Path(name).name.startswith(('08','09','10')):
            if sha256(root/name)!=digest:raise ValueError('Original log experiment changed: '+name)
    daily=canonical_csv(m5,records['milestone5'],'reports/m5_daily_accounting.csv',
                        ['date','executed_target_origin','return_target_origin','active_target_origin'])
    holdings=canonical_csv(m5,records['milestone5'],'reports/m5_holdings.csv',['date'])
    dates=market_sessions();dates=dates[(dates>=targets.target_start_date.min())&(dates<=targets.horizon_end_date.max())]
    accounting=validate_accounting(daily,holdings,returns,targets,dates)
    selected=snapshot_dates(targets.forecast_date,daily.date.unique())
    m4=bundles['milestone4'];r4=records['milestone4']
    corr=canonical_csv(m4,r4,'reports/m4_correlations.csv',['forecast_date'])
    cov=canonical_csv(m4,r4,'reports/m4_covariances.csv',['forecast_date'])
    forecasts=read_exante_forecasts((bundles['milestone3_v2']/'reports/ml_v2_all_model_forecasts.csv').read_bytes())
    matrices={}
    for date in selected.values():
        c=corr[(corr.forecast_date==date)&(corr.matrix_type=='shrunk_correlation')]
        if len(c)!=16 or c.duplicated(['row_etf','column_etf']).any():raise ValueError('Incomplete original M4 correlation matrix.')
        correlation=c.pivot(index='row_etf',columns='column_etf',values='value').loc[list(ASSETS),list(ASSETS)]
        matrix_diagnostics(correlation,correlation=True);variances={};covariances={}
        for model in MODELS:
            g=cov[(cov.forecast_date==date)&(cov.model==model)]
            f=forecasts[(forecasts.forecast_date==date)&(forecasts.model==model)]
            if len(g)!=16 or g.duplicated(['row_etf','column_etf']).any() or len(f)!=4 or f.etf.duplicated().any():raise ValueError('Incomplete original covariance/variance vector.')
            sigma=g.pivot(index='row_etf',columns='column_etf',values='daily_covariance').loc[list(ASSETS),list(ASSETS)]
            v=f.set_index('etf').loc[list(ASSETS),'predicted_variance'];matrix_diagnostics(sigma)
            if not np.isfinite(v).all() or (v<=0).any():raise ValueError('Invalid saved forecast variance.')
            close(np.diag(sigma),v,'original covariance diagonal',atol=0)
            close(sigma,np.outer(np.sqrt(v),np.sqrt(v))*correlation.to_numpy(),'original covariance reconstruction',atol=0)
            variances[model]=v;covariances[model]=sigma
        matrices[date]=dict(correlation=correlation,variances=variances,covariances=covariances)
    context=canonical_csv(m5,records['milestone5'],'reports/m5_performance_summary.csv')
    context=context[context.cost_bps==10].copy()
    if len(context)!=12 or context.duplicated(['period','strategy']).any():raise ValueError('Invalid saved M5 primary summary.')
    provenance=dict(legacy_input_lineage=lineage,completion_sha256={name:sha256(b/'completion.json') for name,b in bundles.items()},
                    canonical_bundles={name:str(b.relative_to(root)) for name,b in bundles.items()},
                    primary_ledger_sha256=sha256(m5/'reports/m5_daily_accounting.csv'),holdings_sha256=sha256(m5/'reports/m5_holdings.csv'),
                    m5_configuration_sha256=sha256(frozen),context_sha256=sha256(m5/'reports/m5_performance_summary.csv'),
                    m4_correlations_sha256=sha256(m4/'reports/m4_correlations.csv'),m4_covariances_sha256=sha256(m4/'reports/m4_covariances.csv'),
                    v3_preservation_completion_sha256=v3_bindings,original_archive_manifest_sha256=sha256(archive/'archive_manifest.json'),
                    accounting_verification=accounting)
    return dict(daily=daily[daily.cost_bps==10].copy(),holdings=holdings[holdings.cost_bps==10].copy(),
                returns=returns,targets=targets,matrices=matrices,snapshot_dates=selected,context=context),provenance
