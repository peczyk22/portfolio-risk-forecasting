"""Milestone 4: frozen ex-ante covariance/target-allocation experiment, no backtest."""
from datetime import datetime,timezone
from importlib.metadata import version
from pathlib import Path
import hashlib,json,os
import numpy as np
import pandas as pd
from .publication import staged_run,publish_run,sha256
from .portfolio_inputs import OriginInputs,load_origin_inputs,validate_origin_packet
from .portfolio_math import (ASSETS,MODELS,STRATEGIES,STRATEGY_MODELS,WINDOW,SHRINKAGE,CAP,
    FEASIBILITY_TOL,MATRIX_TOL,GAP_TOL,SOLVER_OPTIONS,validate_history,validate_weights,
    matrix_diagnostics,trailing_correlations,covariance_from_variances,inverse_historical_volatility,
    minimum_variance,portfolio_risk)

PROTOCOL = dict(assets=list(ASSETS),models=list(MODELS),correlation_window=WINDOW,
                correlation_estimator='trailing sample Pearson correlation, including origin return',
                identity_shrinkage=SHRINKAGE,horizon_sessions=21,
                forecast_units='average daily decimal variance over next 21 sessions',
                correlation_horizon_assumption='constant correlation over forecast horizon',
                objective='global minimum of w.T @ daily_covariance @ w, no return forecast',
                lower_weight=0.,upper_weight=CAP,weight_sum=1.,
                schedule='unchanged M2/M3 disjoint 21-session validation/test block origins, after close',
                strategies=list(STRATEGIES),strategy_models=STRATEGY_MODELS,
                inverse_volatility='sample std ddof=1; w_i=min(.40,k/sd_i), sum=1 via water filling',
                risk_comparison='all six targets cross-evaluated under each covariance model',
                solver=dict(method='SLSQP',options=SOLVER_OPTIONS,initial_weights=[.25]*4,
                            analytic_gradient=True,objective_scaling='divide by largest diagonal variance',
                            feasibility_tolerance=FEASIBILITY_TOL,global_gap_tolerance=GAP_TOL),
                matrix_relative_psd_tolerance=MATRIX_TOL,
                allocation_changes='L1 and half-L1 of successive targets, without holding drift or execution',
                scope='target allocations and predicted risk only; no realised strategy performance',
                prior_inspection='Forecast test scores inspected before portfolio protocol; no performance tuning')


def freeze_protocol(root: Path,provenance: dict) -> tuple[Path,str]:
    """Persist protocol/input binding before allocation construction, never overwrite."""
    path=root/'reports/decisions/m4_portfolio_configuration.json'
    digest_path=path.with_suffix('.sha256')
    path.parent.mkdir(parents=True,exist_ok=True)
    specification=dict(protocol=PROTOCOL,input_provenance=provenance)
    if path.exists():
        if not digest_path.is_file() or digest_path.read_text().strip()!=sha256(path):
            raise ValueError('Frozen portfolio configuration checksum mismatch or missing checksum.')
        if json.loads(path.read_text())['specification']!=specification:
            raise ValueError('Frozen portfolio protocol/inputs differ; use a separately declared research root.')
    else:
        with path.open('x') as stream:
            json.dump(dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),specification=specification),stream,indent=2)
            stream.write('\n')
        with digest_path.open('x') as stream:
            stream.write(sha256(path)+'\n')
    return path,sha256(path)


def allocations_at_origin(packet: OriginInputs) -> dict:
    """The numerical boundary: only a past 252-row window and four forecast vectors."""
    validate_origin_packet(packet)
    if list(packet.forecast_variances.index)!=list(MODELS) or list(packet.forecast_variances.columns)!=list(ASSETS):
        raise ValueError('Forecast variance matrix must have the four prescribed models and ETF order.')
    values=packet.forecast_variances.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values<=0).any():raise ValueError('Invalid model forecast variances.')
    raw,shrunk=trailing_correlations(packet.historical_returns)
    covariance={model:covariance_from_variances(packet.forecast_variances.loc[model],shrunk) for model in MODELS}
    weights={'EqualWeight':pd.Series(.25,index=ASSETS,name='weight'),
             'InverseHistoricalVolatility':inverse_historical_volatility(packet.historical_returns)}
    diagnostics={}
    for strategy,model in STRATEGY_MODELS.items():
        try:weights[strategy],diagnostics[strategy]=minimum_variance(covariance[model])
        except ValueError as exc:
            raise ValueError(f'{strategy} origin {packet.forecast_date.date()}: {exc}') from exc
    # Check the optimum against all six feasible targets under its own covariance.
    for strategy,model in STRATEGY_MODELS.items():
        sigma=covariance[model].to_numpy()
        comparisons={name:float(w.to_numpy()@sigma@w.to_numpy()) for name,w in weights.items()}
        best=min(comparisons.values());own=comparisons[strategy]
        tolerance=GAP_TOL*float(np.diag(sigma).max())
        if own>best+tolerance:raise ValueError('Minimum variance exceeds a feasible comparison portfolio.')
        diagnostics[strategy].update(best_feasible_comparison_variance=best,
                                     excess_over_best_comparison=max(own-best,0.))
    return dict(raw_correlation=raw,shrunk_correlation=shrunk,covariances=covariance,
                weights=weights,optimisation_diagnostics=diagnostics)


def analyse_allocations(packets: tuple[OriginInputs,...]) -> dict[str,pd.DataFrame]:
    """Generate targets, common-model risk comparisons and desired-target changes."""
    if not packets:raise ValueError('No allocation origins.')
    weight_rows=[];risk_rows=[];contribution_rows=[];matrix_rows=[];cov_rows=[];corr_rows=[];optim_rows=[]
    previous={};previous_date=None;previous_period=None
    dates=[packet.forecast_date for packet in packets]
    if dates!=sorted(set(dates)):raise ValueError('Allocation origins must be chronological and unique.')
    for packet in packets:
        result=allocations_at_origin(packet)
        key=dict(period=packet.period,forecast_date=packet.forecast_date,
                 target_start_date=packet.target_start_date,horizon_end_date=packet.horizon_end_date)
        correlation_hash=hashlib.sha256(result['shrunk_correlation'].to_csv().encode()).hexdigest()
        for kind in ['raw_correlation','shrunk_correlation']:
            matrix=result[kind]
            matrix_rows.append(dict(**key,matrix_type=kind,model='Common',
                                    **matrix_diagnostics(matrix,correlation=True),correlation_sha256=correlation_hash))
            for i in ASSETS:
                for j in ASSETS:corr_rows.append(dict(**key,matrix_type=kind,row_etf=i,column_etf=j,value=matrix.loc[i,j]))
        for model,sigma in result['covariances'].items():
            matrix_rows.append(dict(**key,matrix_type='daily_covariance',model=model,
                                    **matrix_diagnostics(sigma),correlation_sha256=correlation_hash))
            for i in ASSETS:
                for j in ASSETS:cov_rows.append(dict(**key,model=model,row_etf=i,column_etf=j,daily_covariance=sigma.loc[i,j]))
        for strategy,weights in result['weights'].items():
            validate_weights(weights)
            w=weights.to_numpy()
            hhi=float(w@w)
            changes=weights-previous[strategy] if strategy in previous else None
            concentration=dict(herfindahl=hhi,effective_assets=1/hhi,maximum_weight=float(w.max()),
                               has_previous_allocation=changes is not None,
                               previous_forecast_date=previous_date,previous_period=previous_period,
                               crosses_period_boundary=previous_period is not None and previous_period!=packet.period,
                               l1_target_change=float(changes.abs().sum()) if changes is not None else np.nan,
                               half_l1_target_change=float(changes.abs().sum()/2) if changes is not None else np.nan)
            for etf in ASSETS:
                weight_rows.append(dict(**key,strategy=strategy,etf=etf,weight=weights[etf],
                                        target_weight_change=changes[etf] if changes is not None else np.nan,**concentration))
            # All targets are compared using each of the four identical-at-origin risk models.
            for risk_model,sigma in result['covariances'].items():
                risk,contributions=portfolio_risk(weights,sigma)
                risk_rows.append(dict(**key,strategy=strategy,risk_model=risk_model,**risk,**concentration))
                for row in contributions.to_dict('records'):
                    contribution_rows.append(dict(**key,strategy=strategy,risk_model=risk_model,**row,
                                                  percentage_contributions_defined=risk['percentage_contributions_defined']))
            if strategy in result['optimisation_diagnostics']:
                optim_rows.append(dict(**key,strategy=strategy,model=STRATEGY_MODELS[strategy],
                                       **result['optimisation_diagnostics'][strategy]))
            previous[strategy]=weights.copy()
        previous_date=packet.forecast_date;previous_period=packet.period
    weights=pd.DataFrame(weight_rows)
    summary=weights.groupby(['period','strategy','etf'],sort=False).weight.agg(
        average_weight='mean',weight_std='std',minimum_weight='min',maximum_weight='max').reset_index()
    risk=pd.DataFrame(risk_rows)
    risk_summary=risk.groupby(['period','strategy','risk_model'],sort=False).agg(
        average_predicted_annualised_volatility=('annualised_volatility','mean'),
        minimum_predicted_annualised_volatility=('annualised_volatility','min'),
        maximum_predicted_annualised_volatility=('annualised_volatility','max')).reset_index()
    return dict(target_weights=weights,predicted_risk=risk,risk_contributions=pd.DataFrame(contribution_rows),
                matrix_diagnostics=pd.DataFrame(matrix_rows),covariances=pd.DataFrame(cov_rows),
                correlations=pd.DataFrame(corr_rows),optimisation_diagnostics=pd.DataFrame(optim_rows),
                allocation_summary=summary,predicted_risk_summary=risk_summary)


def run_portfolios(root: Path) -> dict[str,pd.DataFrame]:
    """Use only existing verified bundles; publish a separate Milestone 4 result bundle."""
    packets,provenance=load_origin_inputs(root)
    frozen_path,frozen_hash=freeze_protocol(root,provenance)
    started=datetime.now(timezone.utc).isoformat()
    print(f'Portfolio protocol frozen; analysing {len(packets)} origins, without realised outcomes.',flush=True)
    tables=analyse_allocations(packets)
    with staged_run(root,'milestone4') as stage:
        report=stage/'reports';report.mkdir(parents=True,exist_ok=True)
        required=[]
        for name,table in tables.items():
            path=f'reports/m4_{name}.csv';table.to_csv(stage/path,index=False);required.append(path)
        (report/'m4_portfolio_configuration.json').write_bytes(frozen_path.read_bytes())
        manifest=dict(analysis_started_at_utc=started,configuration_sha256=frozen_hash,**provenance,
                      origins=len(packets),origins_by_period=pd.Series([p.period for p in packets]).value_counts().to_dict(),
                      strategies=list(STRATEGIES),covariance_models=list(MODELS),units='daily decimal variance; display sqrt(252*variance)',
                      solver_failures=0,scope='ex-ante target allocations only; no investment-return backtest',
                      package_versions={p:version(p) for p in ['numpy','pandas','scipy','matplotlib','exchange_calendars']})
        (report/'m4_experiment.json').write_text(json.dumps(manifest,indent=2)+'\n')
        cache=root/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault('MPLCONFIGDIR',str(cache.resolve()))
        from .portfolio_plots import portfolio_figures
        portfolio_figures(tables,report/'figures')
        required += ['reports/m4_portfolio_configuration.json','reports/m4_experiment.json']
        required += ['reports/figures/'+name for name in ['14_m4_garch_target_weights.png','15_m4_xgboost_target_weights.png',
                     '16_m4_predicted_portfolio_volatility.png','17_m4_allocation_summary.png']]
        publish_run(root,stage,'milestone4',required,('reports/m4_experiment.json',))
    print(f'Published {len(tables["target_weights"])//4} target allocations; all {len(tables["optimisation_diagnostics"])} model optimisations converged.')
    return tables
