"""Frozen M6 stress study in its own result root; prior research is read only."""
from pathlib import Path
from datetime import datetime,timezone
import json
from portfolio_risk.publication import staged_run,publish_run,verify_run
from .specification import PROTOCOL,PIPELINE,code_identity,seal
from .inputs import load_inputs
from .analysis import analyse
from .plots import figures,FIGURES


def run(project: Path,output: Path):
    project=project.resolve();output=output.resolve()
    if output==project or any(output.is_relative_to(project/p) for p in ['src','data','reports','research_archive','research_extensions/xgboost_v3']):
        raise ValueError('M6 requires a separate output root outside all prior research directories.')
    inputs,provenance=load_inputs(project)
    selected={key:str(date.date()) for key,date in inputs['snapshot_dates'].items()}
    path=output/'reports/decisions/m6_stress_configuration.json'
    digest=seal(path,dict(protocol=PROTOCOL,inputs=provenance,selected_snapshots=selected,code=code_identity()))
    started=datetime.now(timezone.utc).isoformat()
    print('M6 protocol/source/inputs frozen; analysing fixed episodes, shocks and covariance grid.',flush=True)
    tables=analyse(inputs)
    with staged_run(output,PIPELINE) as stage:
        folder=stage/'reports';folder.mkdir(parents=True,exist_ok=True);required=[]
        for name,frame in tables.items():
            relative=f'reports/m6_{name}.csv';frame.to_csv(stage/relative,index=False);required.append(relative)
        (folder/'m6_stress_configuration.json').write_bytes(path.read_bytes())
        manifest=dict(experiment='Milestone6-Stress',analysis_started_at_utc=started,configuration_sha256=digest,
                      input_provenance=provenance,extension_code_identity=code_identity(),snapshots=selected,
                      output_rows={name:len(frame) for name,frame in tables.items()},
                      original_backtest_cost_bps=10,forecast_models_refitted=0,portfolios_optimised=0,backtests_rerun=0,
                      scope='retrospective episodes, deterministic one-session shocks and covariance-risk sensitivity; no scenario probabilities')
        (folder/'m6_experiment.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        figures(tables,folder/'figures')
        required+=['reports/m6_stress_configuration.json','reports/m6_experiment.json']
        required+=['reports/figures/'+name for name in FIGURES]
        publish_run(output,stage,PIPELINE,required,('reports/m6_experiment.json',))
    bundle,record=verify_run(output,PIPELINE)
    print(f'Published M6: {len(tables["historical_crisis_performance"])} historical cases, {len(tables["hypothetical_shocks"])} shocks, {len(tables["covariance_stress_risk"])} covariance-risk cases; {len(record["artifacts"])} verified artifacts.',flush=True)
    return bundle
