"""Verify completed V3 in a separate working directory with fitting disabled."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,shutil
from portfolio_risk.publication import verify_run,sha256
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research_extensions/xgboost_v3/experiment'


def main():
    bundle,record=verify_run(OUT,'XGBoost-Tuned-v3')
    protected={str(p.relative_to(OUT)):sha256(p) for folder in ['reports','state'] for p in (OUT/folder).rglob('*') if p.is_file()}
    with tempfile.TemporaryDirectory(prefix='xgboost-v3-verification-') as name:
        work=Path(name)
        env=dict(os.environ,PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'src'),MPLCONFIGDIR=str(OUT/'.cache/matplotlib'))
        code='''import sys,runpy
from xgboost import XGBRegressor
def forbidden(*args,**kwargs):raise AssertionError("A completed experiment must not fit any estimator")
XGBRegressor.fit=forbidden
sys.argv=["xgboost_v3","--project-root",sys.argv[1],"--output-root",sys.argv[2]]
runpy.run_module("research_extensions.xgboost_v3",run_name="__main__")
'''
        result=subprocess.run([sys.executable,'-c',code,str(ROOT),str(OUT)],cwd=work,env=env,capture_output=True,text=True)
        (ROOT/'audit/xgboost_v3_idempotent_run.log').write_text(result.stdout+result.stderr)
        assert result.returncode==0,result.stderr
        assert 'no fits or test re-evaluation performed' in result.stdout
        assert all(sha256(OUT/path)==digest for path,digest in protected.items())
        # Verify detection in a disposable result copy, without touching the experiment.
        clone=work/'clone'
        for relative in record['artifacts']:
            path=clone/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(bundle/relative,path)
        target=clone/bundle.relative_to(OUT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(bundle,target)
        shutil.copy2(bundle.parent/'current.json',target.parent/'current.json')
        verify_run(clone,'XGBoost-Tuned-v3')
        path=clone/'reports/v3_selected_forecasts.csv';path.write_bytes(path.read_bytes()+b'\n')
        try:verify_run(clone,'XGBoost-Tuned-v3')
        except ValueError:pass
        else:raise AssertionError('Edited projection was not rejected')
        verify_run(clone,'XGBoost-Tuned-v3',projections=False)
    before=json.loads((ROOT/'audit/xgboost_v3_prior_artifacts.json').read_text())
    assert all(sha256(ROOT/path)==digest for path,digest in before.items())
    evidence=dict(status='passed',completed_artifacts_unchanged=len(record['artifacts']),protected_v3_files_unchanged=len(protected),
                  prior_files_unchanged=len(before),fitting_disabled=True,isolated_working_directory=True,
                  full_test_refitted=False,edited_copy_rejected=True,temporary_root_retained=False,
                  scope='verified deterministic reuse; fresh selected-model fits are independently sampled in the reference audit')
    (ROOT/'audit/xgboost_v3_reproducibility_results.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':main()
