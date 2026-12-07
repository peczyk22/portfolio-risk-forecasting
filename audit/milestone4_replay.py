"""Replay only M4 against copies of verified bundles; never rerun forecasting."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile
from portfolio_risk.publication import verify_run

ROOT=Path(__file__).resolve().parents[1]


def main():
    original,record=verify_run(ROOT,'milestone4')
    with tempfile.TemporaryDirectory(prefix='portfolio-m4-replay-') as name:
        destination=Path(name)
        for pipeline in ['milestone1','milestone2','milestone3_v2']:
            bundle,upstream=verify_run(ROOT,pipeline)
            for relative in upstream['artifacts']:
                path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(bundle/relative,path)
            path=destination/bundle.relative_to(ROOT);path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(bundle,path)
            shutil.copy2(bundle.parent/'current.json',path.parent/'current.json')
        for relative in ['data/raw/etf_prices.csv','data/raw/etf_prices.metadata.json',
                         'reports/decisions/m4_portfolio_configuration.json','reports/decisions/m4_portfolio_configuration.sha256']:
            path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,path)
        frozen=(destination/'reports/decisions/m4_portfolio_configuration.json').read_bytes()
        env=dict(os.environ,MPLCONFIGDIR=str(destination/'.cache/matplotlib'))
        result=subprocess.run([sys.executable,'-m','portfolio_risk','allocate','--root',str(destination)],
                              capture_output=True,text=True,env=env)
        (ROOT/'audit/milestone4_replay_run.log').write_text(result.stdout+result.stderr)
        assert result.returncode==0,result.stderr
        replay,replayed=verify_run(destination,'milestone4')
        assert (destination/'reports/decisions/m4_portfolio_configuration.json').read_bytes()==frozen
        identical=[]
        for relative in record['artifacts']:
            if relative=='reports/m4_experiment.json':continue  # fresh completion timestamps by design
            assert (replay/relative).read_bytes()==(original/relative).read_bytes(),relative
            identical.append(relative)
        result=dict(status='passed',exit_code=result.returncode,identical_artifacts=identical,
                    byte_identical_count=len(identical),frozen_configuration_unchanged=True,
                    method='same source, separate temporary output root with verified input-bundle copies; no retraining',
                    temporary_root_retained=False)
        (ROOT/'audit/milestone4_replay_results.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))


if __name__=='__main__':main()
