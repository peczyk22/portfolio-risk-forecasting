"""Frozen Milestone 5 adjusted-close backtest; reuse every existing allocation."""
from datetime import datetime,timezone
from importlib.metadata import version
from pathlib import Path
import json,os
import pandas as pd
from .publication import source_identity,sha256,staged_run,publish_run
from .portfolio_math import ASSETS,STRATEGIES
from .backtest_inputs import load_backtest_inputs
from .backtest_engine import simulate_strategy,ACCOUNTING_TOL
from .backtest_evaluation import (PAIRS,BOOTSTRAP_SEED,BOOTSTRAP_LENGTH,BOOTSTRAP_REPS,
    period_paths,realised_summary,paired_comparisons,volatility_uncertainty,risk_diagnostics)

COST_SCENARIOS=(0,5,10,20)
PRIMARY_COST=10
FIGURES=('18_m5_net_wealth.png','19_m5_realised_volatility.png','20_m5_maximum_drawdown.png',
         '21_m5_gross_vs_net.png','22_m5_turnover_costs.png','23_m5_garch_xgboost.png')
PROTOCOL=dict(assets=list(ASSETS),strategies=list(STRATEGIES),
              targets='exact canonical M4 target bytes; no regeneration, optimisation or tuning',
              schedule='all existing 104 origins, unchanged 21-session blocks; bindings below',
              execution='origin close t; execute next XNYS session close t+1 AFTER old holdings earn its return; new weights earn t+2',
              initial_state='wealth 1 at first origin; 100% cash, zero cash interest until first next-session-close trade',
              continuation='single uninterrupted path through validation/test boundary',
              holdings='ETF dollar positions compound adjusted-close returns; natural drift, no daily target reset',
              target_cap='40% only immediately after trades; drift above cap allowed',
              cost_scenarios_bps=list(COST_SCENARIOS),primary_cost_bps=PRIMARY_COST,
              fees='c times actual ETF purchases plus sales; initial purchases included',
              funding='solve z+c*sum(abs(target*z-pretrade_holdings/pretrade_wealth))=1 on [0,1]',
              root_solver=dict(method='brentq',xtol=5e-15,rtol='4*machine epsilon',accounting_relative_tolerance=ACCOUNTING_TOL),
              terminal='mark to market on 2026-09-10, no liquidation; exclude 14 later sessions',
              evaluation_periods=dict(validation=['2018-01-02','2020-12-31'],test=['2021-01-04','2026-09-10']),
              subperiod='growth/drawdowns rebase to beginning wealth; actual holdings and wealth never reset',
              annualisation=252,risk_free_return=0.,
              metrics=['total compounded return','geometric annualised growth','sample annualised volatility ddof=1',
                       'sqrt(252)*mean daily return/sample daily std, zero risk-free assumption',
                       'maximum drawdown including subperiod initial capital',
                       'daily empirical inverse-CDF loss VaR 95/99, exact fractional-tail ES 95/99',
                       'fees in original wealth units, fees/subperiod initial wealth, fees/traded ETF notional',
                       'sum ETF buy+sell/pretrade wealth; half that notional, including initial entry',
                       'rebalance count','postclose average/max HHI and maximum ETF weight',
                       'subperiod normalised ending wealth and continuous ending wealth'],
              benchmarks='same four-ETF scheduled EqualWeight; not ten-ETF M1 daily benchmark; 0bp gross versus all cost scenarios',
              primary_pairs=[list(p) for p in PAIRS],
              uncertainty=dict(statistic='annualised net-volatility A minus B, negative favors A',
                               scenario_bps=PRIMARY_COST,method='paired noncircular moving-block percentile bootstrap',
                               block_sessions=BOOTSTRAP_LENGTH,resamples=BOOTSTRAP_REPS,seed=BOOTSTRAP_SEED,
                               rng_order='one numpy default_rng, validation then test, same index vector across all six strategies',
                               individual_interval=.95,bonferroni_family_size=4,individual_family_interval=.9875,
                               family='four preset comparisons separately per period',
                               scope='descriptive conditional-on-path intervals; no adaptive refitting/resimulation; no p-values'),
              risk_diagnostics='fixed-target frictionless constant-mix second moment on original 21-session window under all M4 risk models; actual shifted holding intervals reported separately without forecast-error scores',
              exclusions='no leverage, shorts, tax, financing, cash yield, observed spread model, extra slippage or terminal liquidation',
              interpretation='exploratory adjusted-close total-return-proxy simulation; prior forecast test-score inspection; no causal/live investability claim')


def freeze_backtest(root: Path,provenance: dict) -> tuple[Path,str]:
    """Seal protocol, input hashes and implementation BEFORE historical accounting."""
    path=root/'reports/decisions/m5_backtest_configuration.json';digest=path.with_suffix('.sha256')
    path.parent.mkdir(parents=True,exist_ok=True)
    specification=dict(protocol=PROTOCOL,input_provenance=provenance)
    if path.exists():
        if not digest.is_file() or digest.read_text().strip()!=sha256(path):
            raise ValueError('Frozen M5 configuration checksum mismatch.')
        saved=json.loads(path.read_text())
        if saved.get('specification')!=specification:raise ValueError('Frozen M5 protocol/input binding differs; preserve it and declare a separate research root.')
        if saved.get('source_identity')!=source_identity():raise ValueError('Source differs from the frozen M5 implementation; investigate before a separately recorded correction.')
    else:
        with path.open('x') as stream:
            json.dump(dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),specification=specification,
                           source_identity=source_identity()),stream,indent=2);stream.write('\n')
        with digest.open('x') as stream:stream.write(sha256(path)+'\n')
    return path,sha256(path)


def analyse_backtest(returns: pd.DataFrame,targets: pd.DataFrame,predicted: pd.DataFrame) -> dict[str,pd.DataFrame]:
    first=targets.target_start_date.min();last=targets.horizon_end_date.max()
    market=returns.loc[first:last,list(ASSETS)]
    paths=[];holdings=[]
    for strategy in STRATEGIES:
        wide=targets[targets.strategy==strategy].pivot(index='forecast_date',columns='etf',values='weight').sort_index().loc[:,list(ASSETS)]
        for bps in COST_SCENARIOS:
            try:d,h=simulate_strategy(market,wide,bps)
            except ValueError as exc:raise ValueError(f'{strategy}, cost={bps}bp: {exc}') from exc
            d['strategy']=strategy;h['strategy']=strategy;paths.append(d);holdings.append(h)
    daily=pd.concat(paths,ignore_index=True);positions=pd.concat(holdings,ignore_index=True)
    summary=realised_summary(daily)
    ci,draws=volatility_uncertainty(daily)
    fixed,calibration,intervals=risk_diagnostics(returns,targets,predicted,daily)
    return dict(daily_accounting=daily,holdings=positions,trades=daily[daily.rebalance].copy(),
                period_paths=period_paths(daily),performance_summary=summary,paired_comparisons=paired_comparisons(summary),
                volatility_uncertainty=ci,bootstrap_draws=draws,forecast_risk_diagnostics=fixed,
                forecast_risk_summary=calibration,holding_intervals=intervals)


def run_backtest(root: Path) -> dict[str,pd.DataFrame]:
    returns,targets,predicted,provenance=load_backtest_inputs(root)
    frozen,digest=freeze_backtest(root,provenance)
    started=datetime.now(timezone.utc).isoformat()
    print('Milestone 5 protocol/source/inputs frozen. Beginning historical accounting.',flush=True)
    tables=analyse_backtest(returns,targets,predicted)
    with staged_run(root,'milestone5') as stage:
        report=stage/'reports';report.mkdir(parents=True,exist_ok=True);required=[]
        for name,frame in tables.items():
            path=f'reports/m5_{name}.csv';frame.to_csv(stage/path,index=False);required.append(path)
        (report/'m5_backtest_configuration.json').write_bytes(frozen.read_bytes())
        daily=tables['daily_accounting']
        manifest=dict(analysis_started_at_utc=started,frozen_configuration_sha256=digest,**provenance,
                      sessions=int(daily.date.nunique()),strategies=list(STRATEGIES),cost_scenarios_bps=list(COST_SCENARIOS),
                      origin_count=int(targets.forecast_date.nunique()),daily_accounting_rows=len(daily),
                      trade_count=len(tables['trades']),failures=0,
                      package_versions={p:version(p) for p in ['numpy','pandas','scipy','matplotlib','exchange_calendars']},
                      scope='historical adjusted-close total-return proxy; no observed execution or live-strategy claim')
        (report/'m5_experiment.json').write_text(json.dumps(manifest,indent=2)+'\n')
        cache=root/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True);os.environ.setdefault('MPLCONFIGDIR',str(cache.resolve()))
        from .backtest_plots import backtest_figures
        backtest_figures(tables,report/'figures')
        required += ['reports/m5_backtest_configuration.json','reports/m5_experiment.json']
        required += ['reports/figures/'+name for name in FIGURES]
        publish_run(root,stage,'milestone5',required,('reports/m5_experiment.json',))
    print(f'Published {len(daily)} daily accounts across {daily.date.nunique()} sessions; {len(tables["trades"])} trades, zero accounting failures.',flush=True)
    return tables
