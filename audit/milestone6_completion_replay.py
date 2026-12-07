"""Separate-root replay of fixed M6 arithmetic, forbidding fits/allocations/backtests."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,shutil,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from portfolio_risk.publication import verify_run,sha256
ORIGINAL=ROOT/'research_extensions/milestone6/completed_experiment'


def worker(output):
    def forbidden(*a,**kw):raise AssertionError('A model fit, allocation or backtest was attempted during M6 replay.')
    from xgboost import XGBRegressor
    from arch.univariate.base import ARCHModel
    import portfolio_risk.forecast_models as fm
    import portfolio_risk.portfolio_math as pm
    import portfolio_risk.portfolio_allocation as pa
    import portfolio_risk.backtest_engine as be
    XGBRegressor.fit=forbidden;ARCHModel.fit=forbidden
    for name in ['historical_variance','ewma_variance','garch_variance']:setattr(fm,name,forbidden)
    for name in ['minimum_variance','minimize','inverse_historical_volatility','capped_proportional']:setattr(pm,name,forbidden)
    pa.allocations_at_origin=forbidden;pa.analyse_allocations=forbidden;pa.run_portfolios=forbidden
    be.simulate_strategy=forbidden;be.rebalance=forbidden
    from research_extensions.milestone6.completion.experiment import run
    run(ROOT,Path(output))


def run():
    bundle,record=verify_run(ORIGINAL,'milestone6_complete')
    original={str(p.relative_to(ORIGINAL)):sha256(p) for p in ORIGINAL.rglob('*') if p.is_file()}
    protected=json.loads((ROOT/'audit/milestone6_completion_prior_artifacts.json').read_text())
    with tempfile.TemporaryDirectory(prefix='portfolio-m6-replay-') as temporary:
        output=Path(temporary)/'m6';decisions=output/'reports/decisions';decisions.mkdir(parents=True)
        for name in ['m6_completion_configuration.json','m6_completion_configuration.sha256']:
            shutil.copyfile(ORIGINAL/'reports/decisions'/name,decisions/name)
        env=os.environ.copy();env['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
        log=ROOT/'audit/milestone6_completion_replay_worker.log'
        with log.open('w') as stream:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(output)],cwd=temporary,env=env,stdout=stream,stderr=subprocess.STDOUT)
        assert result.returncode==0,log.read_text()
        replay,rr=verify_run(output,'milestone6_complete');matched=[]
        for name,digest in record['artifacts'].items():
            if name=='reports/m6_stress_completion_experiment.json':continue
            assert rr['artifacts'][name]==digest,name;matched.append(name)
        a=json.loads((bundle/'reports/m6_stress_completion_experiment.json').read_text());b=json.loads((replay/'reports/m6_stress_completion_experiment.json').read_text())
        for key in ['analysis_started_at_utc','completed_at_utc']:a.pop(key);b.pop(key)
        assert a==b,'Only manifest run timestamps may change.'
        projection=output/'reports/m6_hypothetical_shocks.csv';contents=projection.read_bytes();projection.write_bytes(contents+b'changed\n')
        try:verify_run(output,'milestone6_complete')
        except ValueError:rejected=True
        else:raise AssertionError('Altered disposable projection accepted.')
        verify_run(output,'milestone6_complete',projections=False)
        projection.write_bytes(contents);verify_run(output,'milestone6_complete')
        assert all(sha256(ORIGINAL/name)==digest for name,digest in original.items())
        assert all(sha256(ROOT/name)==digest for name,digest in protected.items())
        result=dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),outcome='passed',worker_exit_code=result.returncode,
                    deterministic_artifacts_identical=len(matched),matched_artifacts=matched,original_m6_files_unchanged=len(original),prior_files_unchanged=len(protected),
                    disposable_projection_tampering_rejected=rejected,manifest_identical_except_two_run_timestamps=True,
                    execution_guard='XGBRegressor.fit, ARCHModel.fit, all baseline forecasters, portfolio optimisation/allocation and historical strategy simulation/rebalance disabled in fresh worker; no forbidden call occurred.',
                    boundary='Fresh deterministic M6 arithmetic and plots in separate working/output directory, original saved verified inputs and installed environment; not model refitting or a clean-machine installation.')
        (ROOT/'audit/milestone6_completion_replay_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2])
    else:run()
