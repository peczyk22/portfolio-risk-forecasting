"""Three distinct exercises: observed episodes, standalone shocks and covariance risk."""
import hashlib
import numpy as np
import pandas as pd
from portfolio_risk.panel_validation import market_sessions
from portfolio_risk.risk import annualised_volatility,historical_var_es
from portfolio_risk.portfolio_math import matrix_diagnostics
from .specification import ASSETS,EXPOSURES,STRATEGIES,MODELS,WINDOWS,SHOCKS,MULTIPLIERS,BLENDS
from .mathematics import invested_weights,shock,stress_covariance,covariance_risk


def crisis_analysis(daily):
    performance=[];paths=[];calendar=market_sessions()
    for scenario,definition in WINDOWS.items():
        dates=calendar[(calendar>=definition['start'])&(calendar<=definition['end'])]
        if len(dates)<2:raise ValueError('Crisis window requires at least two exchange sessions.')
        previous=calendar[calendar.get_loc(dates[0])-1]
        for strategy in STRATEGIES:
            g=daily[(daily.strategy==strategy)&(daily.cost_bps==10)&daily.date.isin(dates)].sort_values('date')
            if len(g)!=len(dates) or not pd.DatetimeIndex(g.date).equals(dates):raise ValueError('Incomplete crisis-window daily accounts.')
            r=g.net_return;values=r.to_numpy();base=float(g.beginning_wealth.iloc[0]);wealth=g.ending_wealth.to_numpy()/base
            if not np.isfinite(values).all() or (values<=-1).any() or base<=0 or not np.allclose(np.cumprod(1+values),wealth,rtol=2e-12,atol=0):
                raise ValueError('Crisis-window wealth/return compounding mismatch.')
            peak=np.maximum.accumulate(np.r_[1.,wealth])[1:];dd=wealth/peak-1
            v95,e95=historical_var_es(r,.95);v99,e99=historical_var_es(r,.99)
            key=dict(scenario=scenario,episode=definition['name'],strategy=strategy,cost_bps=10,
                     window_start=dates[0],window_end=dates[-1],reference_close=previous,sessions=len(dates))
            performance.append(dict(**key,starting_wealth=base,ending_wealth=float(g.ending_wealth.iloc[-1]),
                                    window_return=float(wealth[-1]-1),maximum_drawdown=float(dd.min()),
                                    annualised_realised_volatility=annualised_volatility(r),worst_daily_return=float(r.min()),
                                    largest_daily_loss=max(-float(r.min()),0.),daily_var_95=v95,daily_es_95=e95,daily_var_99=v99,daily_es_99=e99,
                                    empirical_tail_mass_95=.05*len(g),empirical_tail_mass_99=.01*len(g),
                                    tail_limit='retrospective, very few tail observations; not a forward probability model',
                                    executions=int(g.rebalance.sum()),two_sided_turnover=float(g.two_sided_turnover.sum()),
                                    half_notional_turnover=float(g.half_notional_turnover.sum()),traded_notional=float(g.traded_notional.sum()),
                                    transaction_cost=float(g.transaction_cost.sum()),fees_over_window_start=float(g.transaction_cost.sum()/base)))
            for j,row in enumerate(g.itertuples(index=False)):
                paths.append(dict(**key,date=row.date,original_beginning_wealth=row.beginning_wealth,
                                  original_ending_wealth=row.ending_wealth,original_net_return=row.net_return,
                                  window_normalised_wealth=wealth[j],window_drawdown=dd[j],
                                  original_transaction_cost=row.transaction_cost,original_rebalance=row.rebalance))
    return pd.DataFrame(performance),pd.DataFrame(paths)


def extract_snapshots(daily,holdings,selected_dates):
    """Filter post-close saved state first; later observations cannot influence it."""
    summaries=[];rows=[];lookup={}
    for threshold,date in selected_dates.items():
        for strategy in STRATEGIES:
            d=daily[(daily.strategy==strategy)&(daily.cost_bps==10)&(daily.date==date)]
            h=holdings[(holdings.strategy==strategy)&(holdings.cost_bps==10)&(holdings.date==date)]
            if len(d)!=1 or len(h)!=4 or h.etf.duplicated().any() or set(h.etf)!=set(ASSETS):raise ValueError('Incomplete actual snapshot holdings/account.')
            d=d.iloc[0];h=h.set_index('etf').loc[list(ASSETS)]
            cash=float(d.ending_cash);wealth=float(d.ending_wealth)
            if not np.isfinite(wealth) or wealth<=0 or not np.isfinite(cash) or cash<0:raise ValueError('Invalid snapshot cash/wealth.')
            weights=pd.Series(np.r_[h.posttrade_weight.to_numpy(),cash/wealth],index=EXPOSURES)
            invested_weights(weights)
            if not np.isfinite(h.posttrade_holding).all() or (h.posttrade_holding<0).any() or not np.allclose(h.posttrade_holding/wealth,weights.iloc[:4],rtol=2e-12,atol=2e-14):
                raise ValueError('Snapshot dollars/weights mismatch.')
            history=daily[(daily.strategy==strategy)&(daily.cost_bps==10)&(daily.date<=date)&daily.rebalance]
            if history.empty:raise ValueError('No prior executed position for snapshot.')
            last=history.sort_values('date').iloc[-1]
            if not last.executed_target_origin<last.date or last.date>date or d.active_target_origin!=last.executed_target_origin:
                raise ValueError('Snapshot active holdings contain an unexecuted/future target.')
            key=dict(snapshot_threshold=threshold,snapshot_date=date,strategy=strategy,cost_bps=10)
            summaries.append(dict(**key,wealth=wealth,cash_holding=cash,cash_weight=cash/wealth,
                                  active_target_origin=d.active_target_origin,last_execution_date=last.date,
                                  herfindahl=float(weights@weights),maximum_etf_weight=float(weights.iloc[:4].max()),
                                  l1_drift_from_executed_target=float(np.abs(weights.iloc[:4].to_numpy()-h.target_weight.to_numpy()).sum())))
            for i,e in enumerate(EXPOSURES):
                intended=float(h.target_weight.iloc[i]) if i<4 else 0.
                value=float(h.posttrade_holding.iloc[i]) if i<4 else cash
                rows.append(dict(**key,etf=e,holding=value,weight=weights.iloc[i],
                                 last_executed_target_weight=intended,weight_drift=weights.iloc[i]-intended))
            lookup[(threshold,strategy)]=(wealth,weights)
    return pd.DataFrame(summaries),pd.DataFrame(rows),lookup


def analyse(inputs):
    daily=inputs['daily'];holdings=inputs['holdings'];selected=inputs['snapshot_dates']
    historical,paths=crisis_analysis(daily)
    snapshots,snapshot_holdings,weights=extract_snapshots(daily,holdings,selected)
    shock_rows=[];pnl_rows=[];risk_rows=[];rc_rows=[];matrix_rows=[];cov_rows=[];corr_rows=[];variance_rows=[]
    for threshold,date in selected.items():
        for scenario,definition in SHOCKS.items():
            returns=pd.Series(definition['returns'],index=ASSETS,dtype=float)
            for strategy in STRATEGIES:
                wealth,w=weights[(threshold,strategy)];risk,positions=shock(wealth,w,returns)
                key=dict(snapshot_threshold=threshold,snapshot_date=date,strategy=strategy,scenario=scenario,scenario_name=definition['name'])
                shock_rows.append(dict(**key,starting_wealth=wealth,**risk))
                for row in positions.to_dict('records'):pnl_rows.append(dict(**key,**row))
        original=inputs['matrices'][date]
        original_correlation=original['correlation']
        for model in MODELS:
            v=original['variances'][model]
            for etf in ASSETS:variance_rows.append(dict(snapshot_threshold=threshold,snapshot_date=date,model=model,etf=etf,predicted_daily_variance=v[etf]))
            baselines={strategy:covariance_risk(weights[(threshold,strategy)][1],original['covariances'][model])[0] for strategy in STRATEGIES}
            for multiplier in MULTIPLIERS:
                for blend in BLENDS:
                    correlation,covariance=stress_covariance(v,original_correlation,multiplier,blend)
                    corr_hash=hashlib.sha256(correlation.to_numpy(dtype=float).tobytes()).hexdigest()
                    mkey=dict(snapshot_threshold=threshold,snapshot_date=date,model=model,volatility_multiplier=multiplier,correlation_blend=blend)
                    matrix_rows.append(dict(**mkey,matrix_type='daily_covariance',correlation_sha256=corr_hash,**matrix_diagnostics(covariance)))
                    for i in ASSETS:
                        for j in ASSETS:cov_rows.append(dict(**mkey,row_etf=i,column_etf=j,daily_covariance=covariance.loc[i,j]))
                    if model==MODELS[0] and multiplier==1.:
                        delta=(correlation-original_correlation).to_numpy()[np.triu_indices(4,1)]
                        ckey=dict(snapshot_threshold=threshold,snapshot_date=date,correlation_blend=blend)
                        matrix_rows.append(dict(**ckey,model='Common',volatility_multiplier=1.,matrix_type='correlation',correlation_sha256=corr_hash,
                                                offdiagonal_pairs_increased=int((delta>1e-12).sum()),offdiagonal_pairs_decreased=int((delta<-1e-12).sum()),
                                                minimum_pair_change=float(delta.min()),maximum_pair_change=float(delta.max()),**matrix_diagnostics(correlation,correlation=True)))
                        for i in ASSETS:
                            for j in ASSETS:corr_rows.append(dict(**ckey,row_etf=i,column_etf=j,correlation=correlation.loc[i,j]))
                    for strategy in STRATEGIES:
                        w=weights[(threshold,strategy)][1];result,contributions=covariance_risk(w,covariance);base=baselines[strategy]
                        key=dict(**mkey,strategy=strategy)
                        ratio_defined=base['daily_variance']>0
                        risk_rows.append(dict(**key,**result,baseline_daily_variance=base['daily_variance'],
                                              baseline_annualised_volatility=base['annualised_volatility'],
                                              baseline_diversification_ratio=base['diversification_ratio'],baseline_volatility_reduction=base['volatility_reduction_fraction'],
                                              variance_ratio=result['daily_variance']/base['daily_variance'] if ratio_defined else np.nan,
                                              volatility_ratio=result['annualised_volatility']/base['annualised_volatility'] if ratio_defined else np.nan,
                                              risk_ratio_defined=ratio_defined,daily_variance_change=result['daily_variance']-base['daily_variance'],
                                              annualised_volatility_change=result['annualised_volatility']-base['annualised_volatility'],
                                              diversification_ratio_change=result['diversification_ratio']-base['diversification_ratio'],
                                              volatility_reduction_change=result['volatility_reduction_fraction']-base['volatility_reduction_fraction'],
                                              correlation_sha256=corr_hash))
                        for row in contributions.to_dict('records'):rc_rows.append(dict(**key,**row,risk_percentages_defined=result['risk_percentages_defined']))
    shocks=pd.DataFrame(shock_rows);risk=pd.DataFrame(risk_rows);context=inputs['context'].copy();summary=[]
    for strategy in STRATEGIES:
        c=context[(context.period=='test')&(context.strategy==strategy)]
        if len(c)!=1:raise ValueError('Context must retain all six original M5 test strategies.')
        c=c.iloc[0];row=dict(strategy=strategy,original_test_growth=c.annualised_growth,
                           original_test_volatility=c.annualised_volatility,original_test_drawdown=c.maximum_drawdown)
        for scenario in WINDOWS:
            g=historical[(historical.strategy==strategy)&(historical.scenario==scenario)].iloc[0]
            row[scenario+'_window_return']=g.window_return;row[scenario+'_maximum_drawdown']=g.maximum_drawdown
        g=shocks[shocks.strategy==strategy];worst=g.loc[g.positive_loss_fraction.idxmax()]
        s=risk[risk.strategy==strategy];maximum=s.loc[s.volatility_ratio.idxmax()]
        row.update(worst_defined_hypothetical_loss=worst.positive_loss_fraction,worst_loss_scenario=worst.scenario,
                   worst_loss_snapshot=worst.snapshot_date,maximum_defined_volatility_ratio=maximum.volatility_ratio,
                   maximum_ratio_snapshot=maximum.snapshot_date,maximum_ratio_model=maximum.model,
                   maximum_ratio_multiplier=maximum.volatility_multiplier,maximum_ratio_blend=maximum.correlation_blend)
        summary.append(row)
    return dict(historical_crisis_performance=historical,crisis_paths=paths,snapshot_summary=snapshots,snapshot_holdings=snapshot_holdings,
                hypothetical_shocks=shocks,hypothetical_contributions=pd.DataFrame(pnl_rows),
                forecast_variances=pd.DataFrame(variance_rows),covariance_stress_risk=risk,covariance_stress_contributions=pd.DataFrame(rc_rows),
                covariance_matrices=pd.DataFrame(cov_rows),correlation_matrices=pd.DataFrame(corr_rows),matrix_diagnostics=pd.DataFrame(matrix_rows),
                backtest_context=context,comparison_summary=pd.DataFrame(summary))
