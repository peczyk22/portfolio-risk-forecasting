"""Once-only staged phases: development -> sealed selection -> confirmation -> test."""
from datetime import datetime,timezone
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from portfolio_risk.publication import staged_run,publish_run,verify_run,sha256
from .specification import MODEL,CANDIDATES,PROTOCOL,ASSETS,code_identity,seal
from .inputs import load_inputs,DATES
from .model import forecast_phase,candidate_scores,select_shared
from .evaluation import matched_panel,comparisons,paired_inference,regime_comparisons
from .plots import figures,FIGURES


def records(frame):
    return [{k:(None if pd.isna(v) else v.isoformat() if isinstance(v,pd.Timestamp) else v) for k,v in row.items()} for row in frame.to_dict('records')]


def read_forecasts(path):
    return pd.read_csv(path,float_precision='round_trip',parse_dates=DATES,keep_default_na=True)


def phase_run(output: Path,phase: str,returns,baseline,blocks,candidates,protocol_hash,identity):
    pipeline='v3_'+phase;relative=f'reports/checkpoints/{phase}'
    pointer=output/'reports/runs'/pipeline/'current.json'
    if pointer.exists():
        bundle,_=verify_run(output,pipeline)
        manifest=json.loads((bundle/relative/'manifest.json').read_text())
        if (manifest['protocol_sha256']!=protocol_hash or manifest['candidates']!=list(candidates)
                or manifest['extension_code_identity']!=identity):raise ValueError('V3 checkpoint binding mismatch.')
    else:
        marker=output/f'state/{phase}_started.json';marker.parent.mkdir(parents=True,exist_ok=True)
        if marker.exists():raise ValueError(f'Interrupted {phase} phase has a start record but no verified checkpoint; investigate, do not automatically refit.')
        with marker.open('x') as stream:json.dump(dict(started_at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=protocol_hash,candidates=list(candidates)),stream,indent=2)
        f,a,g,native=forecast_phase(returns,blocks,candidates)
        with staged_run(output,pipeline) as stage:
            folder=stage/relative;folder.mkdir(parents=True,exist_ok=True)
            f.to_csv(folder/'forecasts.csv',index=False);a.to_csv(folder/'training_audit.csv',index=False)
            (folder/'gains.json').write_text(json.dumps(records(g),indent=2,allow_nan=False)+'\n')
            (folder/'native_models.json').write_text(json.dumps(native,indent=2,allow_nan=False)+'\n')
            names=['forecasts.csv','training_audit.csv','gains.json','native_models.json','manifest.json']
            if phase=='development':
                by_etf,scores=candidate_scores(f,blocks)
                by_etf.to_csv(folder/'scores_by_etf.csv',index=False);scores.to_csv(folder/'scores.csv',index=False)
                names+=['scores_by_etf.csv','scores.csv']
            elif f.status.eq('ok').all():
                panel=matched_panel(baseline[baseline.phase==phase],f,blocks,returns.index)
                by_etf,cross=comparisons(panel)
                by_etf.to_csv(folder/'model_comparison.csv',index=False);cross.to_csv(folder/'cross_etf_comparison.csv',index=False)
                names+=['model_comparison.csv','cross_etf_comparison.csv']
            manifest=dict(phase=phase,protocol_sha256=protocol_hash,candidates=list(candidates),
                          extension_code_identity=identity,attempted_fits=len(f),failed_fits=int(f.status.eq('failed').sum()),
                          phase_started_at_utc=json.loads(marker.read_text())['started_at_utc'])
            (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
            publish_run(output,stage,pipeline,[relative+'/'+name for name in names],(relative+'/manifest.json',))
        bundle,_=verify_run(output,pipeline)
    folder=bundle/relative
    f=read_forecasts(folder/'forecasts.csv')
    a=pd.read_csv(folder/'training_audit.csv',float_precision='round_trip')
    gains=pd.DataFrame(json.loads((folder/'gains.json').read_text()))
    native=json.loads((folder/'native_models.json').read_text())
    if phase!='development' and not f.status.eq('ok').all():
        raise ValueError(f'Selected candidate failed in {phase}; failures retained in checkpoint, no fallback/retuning or further evaluation.')
    return f,a,gains,native,bundle


def run(project: Path,output: Path):
    project=project.resolve();output=output.resolve()
    if output==project or any(output.is_relative_to(project/p) for p in ['src','data','reports','research_archive']):
        raise ValueError('V3 requires a separate extension output root, outside prior research directories.')
    returns,baseline,blocks,provenance=load_inputs(project)
    identity=code_identity()
    decisions=output/'reports/decisions'
    protocol_path=decisions/'v3_protocol.json'
    protocol_hash=seal(protocol_path,dict(protocol=PROTOCOL,inputs=provenance,code=identity,
                         schedule=records(blocks[['phase','period',*DATES]])))
    if (output/'reports/runs'/MODEL/'current.json').exists():
        bundle,inventory=verify_run(output,MODEL)
        manifest=json.loads((bundle/'reports/v3_experiment.json').read_text())
        selection=decisions/'v3_frozen_selection.json'
        if (manifest['protocol_sha256']!=protocol_hash or not selection.exists()
                or sha256(selection)!=selection.with_suffix('.sha256').read_text().strip()
                or manifest['selection_sha256']!=sha256(selection)):
            raise ValueError('Completed V3 protocol/selection binding mismatch.')
        print('Verified completed V3 experiment; no fits or test re-evaluation performed.',flush=True)
        return bundle
    development=blocks[blocks.phase=='development']
    dev,dev_audit,dev_gain,dev_native,dev_bundle=phase_run(output,'development',returns,baseline,development,tuple(CANDIDATES),protocol_hash,identity)
    by_etf,scores=candidate_scores(dev,development);chosen=select_shared(scores)
    selection_path=decisions/'v3_frozen_selection.json'
    selection_hash=seal(selection_path,dict(protocol_sha256=protocol_hash,inputs=provenance,code=identity,
                      selected_candidate=chosen,selected_parameters=CANDIDATES[chosen],
                      candidate_scores=records(scores),candidate_scores_by_etf=records(by_etf),
                      development_completion_sha256=sha256(dev_bundle/'completion.json'),
                      rule=PROTOCOL['selection'],tie_break=PROTOCOL['tie_break'],features=PROTOCOL['features'],
                      schedule=records(blocks[['phase','period',*DATES]])))
    print(f'Selected shared candidate {chosen} using development only; selection frozen before confirmation.',flush=True)
    confirmation,conf_audit,conf_gain,conf_native,conf_bundle=phase_run(output,'confirmation',returns,baseline,blocks[blocks.phase=='confirmation'],(chosen,),protocol_hash,identity)
    print('Fixed later-validation confirmation checkpoint completed; beginning frozen historical test.',flush=True)
    test,test_audit,test_gain,test_native,test_bundle=phase_run(output,'test',returns,baseline,blocks[blocks.phase=='test'],(chosen,),protocol_hash,identity)
    selected_dev=dev[dev.candidate==chosen]
    selected=pd.concat([selected_dev,confirmation,test],ignore_index=True)
    panel=matched_panel(baseline,selected,blocks,returns.index)
    comparison,cross=comparisons(panel);differentials,uncertainty=paired_inference(panel)
    gains=pd.concat([dev_gain[dev_gain.candidate==chosen],conf_gain,test_gain],ignore_index=True)
    audits=pd.concat([dev_audit,conf_audit,test_audit],ignore_index=True)
    tables=dict(candidate_definitions=pd.DataFrame([dict(candidate=c,**p) for c,p in CANDIDATES.items()]),
                candidate_forecasts=dev,candidate_scores_by_etf=by_etf,candidate_scores=scores,
                selected_forecasts=selected,all_model_forecasts=panel,model_comparison=comparison,
                cross_etf_comparison=cross,qlike_differences=differentials,qlike_uncertainty=uncertainty,
                regime_comparison=regime_comparisons(panel),feature_importance=gains,training_audit=audits)
    with staged_run(output,MODEL) as stage:
        folder=stage/'reports';folder.mkdir(parents=True,exist_ok=True);required=[]
        for name,frame in tables.items():
            relative=f'reports/v3_{name}.csv';frame.to_csv(stage/relative,index=False);required.append(relative)
        for name,path in [('v3_protocol.json',protocol_path),('v3_frozen_selection.json',selection_path)]:
            (folder/name).write_bytes(path.read_bytes());required.append('reports/'+name)
        (folder/'v3_native_models.json').write_text(json.dumps(dict(**dev_native,**conf_native,**test_native),indent=2)+'\n')
        required+=['reports/v3_native_models.json','reports/v3_experiment.json']
        checkpoint_hashes={p:sha256(b/'completion.json') for p,b in [('development',dev_bundle),('confirmation',conf_bundle),('test',test_bundle)]}
        manifest=dict(experiment=MODEL,protocol_sha256=protocol_hash,selection_sha256=selection_hash,
                      selected_candidate=chosen,selected_parameters=CANDIDATES[chosen],extension_code_identity=identity,
                      input_provenance=provenance,checkpoint_completion_sha256=checkpoint_hashes,
                      fitted_models=len(audits),candidate_forecast_attempts=len(dev),selected_forecasts=len(selected),
                      failed_development_forecasts=int(dev.status.eq('failed').sum()),
                      prior_test_inspection='Historical baseline/v2 outcomes already observed; this is exploratory',
                      scope='forecast extension only; old portfolios/backtests unchanged and not rerun')
        (folder/'v3_experiment.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        figures(tables,folder/'figures',chosen)
        required+=['reports/figures/'+name for name in FIGURES]
        publish_run(output,stage,MODEL,required,('reports/v3_experiment.json',))
    bundle,record=verify_run(output,MODEL)
    print(f'Published {MODEL}: {len(audits)} fits, {len(selected)} selected forecasts, {len(record["artifacts"])} artifacts.',flush=True)
    return bundle
