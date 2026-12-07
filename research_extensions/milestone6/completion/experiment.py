"""Additive publication of all M6 outputs requested in the prompt continuation."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np
import pandas as pd
from portfolio_risk.publication import staged_run,publish_run,verify_run,sha256
from ..specification import PROTOCOL,code_identity as calculation_identity,seal
from ..inputs import load_inputs
from ..analysis import analyse
from .plots import figures,FIGURES

PIPELINE='milestone6_complete'


def delivery_identity():
    files={p.name:sha256(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    return dict(files=files,sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def scenario_definitions(protocol):
    assets=protocol['assets'];shocks=protocol['hypothetical_shocks']
    if assets!=['SPY','TLT','GLD','VNQ'] or list(shocks)!=['S1','S2','S3']:
        raise ValueError('Scenario definitions must retain the original ordered assets and three scenarios.')
    rows=[]
    for name,spec in shocks.items():
        values=np.asarray(spec['returns'])
        if values.shape!=(4,) or values.dtype.kind not in 'fi' or not np.isfinite(values).all() or (values<-1).any():
            raise ValueError('Scenario returns must be four finite numeric simple returns >=-100%.')
        for etf,value in zip([*assets,'CASH'],[*values,0.]):
            rows.append(dict(scenario=name,scenario_name=spec['name'],etf=etf,shock_return=float(value),
                             scenario_type='hypothetical deterministic',horizon_sessions=1,transactions=0,
                             exposure='actual M5 primary-10bp post-close holdings before any next-session trades'))
    return pd.DataFrame(rows)


def verified_inputs(project):
    inputs,provenance=load_inputs(project)
    original=project/'research_extensions/milestone6/experiment'
    bundle,record=verify_run(original,'milestone6')
    path=original/'reports/decisions/m6_stress_configuration.json';frozen=json.loads(path.read_text())
    manifest=json.loads((bundle/'reports/m6_experiment.json').read_text())
    if (sha256(path)!=path.with_suffix('.sha256').read_text().strip() or sha256(path)!=manifest['configuration_sha256']
            or path.read_bytes()!=(bundle/'reports/m6_stress_configuration.json').read_bytes()
            or frozen['specification']['code']!=calculation_identity()
            or frozen['specification']['protocol']!=PROTOCOL or frozen['specification']['inputs']!=provenance):
        raise ValueError('Original M6 source, protocol, configuration or input provenance changed.')
    return inputs,provenance,bundle,record,path


def run(project: Path,output: Path):
    project=project.resolve();output=output.resolve()
    protected=['src','data','reports','research_archive','research_extensions/xgboost_v3','research_extensions/milestone6/experiment']
    if output==project or any(output.is_relative_to(project/p) for p in protected):
        raise ValueError('Completed M6 outputs require a separate root outside previous research outputs.')
    inputs,provenance,bundle,record,original_config=verified_inputs(project)
    spec=dict(purpose='Fulfil continued output/reporting requirements; identical original M6 research calculations and scenarios.',
              original_configuration_sha256=sha256(original_config),original_completion_sha256=sha256(bundle/'completion.json'),
              original_bundle=str(bundle.relative_to(project)),calculation_code=calculation_identity(),delivery_code=delivery_identity(),
              protocol=PROTOCOL,input_provenance=provenance,figures=list(FIGURES),scenario_definition_rows=15,
              timing='Delivery specification sealed after initial M6 outcomes; original research protocol remains unchanged and predates original results.')
    decision=output/'reports/decisions/m6_completion_configuration.json';digest=seal(decision,spec)
    started=datetime.now(timezone.utc).isoformat()
    print('Original M6 and prior research verified; completed-delivery specification sealed.',flush=True)
    tables=analyse(inputs)
    with staged_run(output,PIPELINE) as stage:
        folder=stage/'reports';folder.mkdir(parents=True,exist_ok=True);required=[];matched={}
        for name,frame in tables.items():
            relative=f'reports/m6_{name}.csv';frame.to_csv(stage/relative,index=False)
            if record['artifacts'].get(relative)!=sha256(stage/relative):
                raise ValueError('Completed delivery must preserve original M6 numerical results: '+relative)
            required.append(relative);matched[relative]=sha256(stage/relative)
        definitions=scenario_definitions(PROTOCOL);relative='reports/m6_hypothetical_scenario_definitions.csv'
        definitions.to_csv(stage/relative,index=False);required.append(relative)
        (folder/'m6_stress_configuration.json').write_bytes(original_config.read_bytes())
        (folder/'m6_completion_configuration.json').write_bytes(decision.read_bytes())
        provenance_record=dict(original_m6_configuration_sha256=sha256(original_config),
                               original_m6_completion_sha256=spec['original_completion_sha256'],original_m6_bundle=spec['original_bundle'],
                               original_m6_numerical_outputs_sha256=matched,calculation_code_identity=calculation_identity(),
                               delivery_code_identity=delivery_identity(),input_provenance=provenance)
        (folder/'m6_stress_provenance.json').write_text(json.dumps(provenance_record,indent=2,allow_nan=False)+'\n')
        manifest=dict(experiment='Milestone6-Completed-Delivery',analysis_started_at_utc=started,
                      configuration_sha256=digest,original_research_configuration_sha256=sha256(original_config),
                      delivery_code_identity=delivery_identity(),output_rows={k:len(v) for k,v in tables.items()}|{'hypothetical_scenario_definitions':len(definitions)},
                      original_numerical_artifacts_byte_identical=len(matched),forecast_models_refitted=0,portfolios_optimised=0,backtests_rerun=0,
                      scope='Unchanged frozen M6 research with complete continued output requirements; no new scenarios, inference or selection.')
        (folder/'m6_stress_completion_experiment.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        figures(tables,folder/'figures')
        required += ['reports/'+n for n in ['m6_stress_configuration.json','m6_completion_configuration.json','m6_stress_provenance.json','m6_stress_completion_experiment.json']]
        required += ['reports/figures/'+name for name in FIGURES]
        publish_run(output,stage,PIPELINE,required,('reports/m6_stress_completion_experiment.json',))
    completed,inventory=verify_run(output,PIPELINE)
    print(f'Completed M6: {len(matched)} original numerical CSVs identical; {len(definitions)} scenario definitions; {len(FIGURES)} requested figures; {len(inventory["artifacts"])} verified artifacts.',flush=True)
    return completed
