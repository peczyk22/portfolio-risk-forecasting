"""Replay M5 alone in a temporary root; retain identical verified decisions/inputs."""
from pathlib import Path
import json,os,shutil,subprocess,sys,tempfile
from portfolio_risk.publication import verify_run
ROOT=Path(__file__).resolve().parents[1]


def main():
    original,record=verify_run(ROOT,'milestone5')
    with tempfile.TemporaryDirectory(prefix='portfolio-m5-replay-') as name:
        destination=Path(name)
        for pipeline in ['milestone1','milestone2','milestone3_v2','milestone4']:
            bundle,upstream=verify_run(ROOT,pipeline)
            for relative in upstream['artifacts']:
                path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(bundle/relative,path)
            path=destination/bundle.relative_to(ROOT);path.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(bundle,path)
            shutil.copy2(bundle.parent/'current.json',path.parent/'current.json')
        for relative in ['data/raw/etf_prices.csv','data/raw/etf_prices.metadata.json',
                         'reports/decisions/m4_portfolio_configuration.json','reports/decisions/m4_portfolio_configuration.sha256',
                         'reports/decisions/m5_backtest_configuration.json','reports/decisions/m5_backtest_configuration.sha256']:
            path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,path)
        frozen=(destination/'reports/decisions/m5_backtest_configuration.json').read_bytes()
        env=dict(os.environ,MPLCONFIGDIR=str(destination/'.cache/matplotlib'))
        result=subprocess.run([sys.executable,'-m','portfolio_risk','backtest','--root',str(destination)],capture_output=True,text=True,env=env)
        (ROOT/'audit/milestone5_replay_run.log').write_text(result.stdout+result.stderr)
        assert result.returncode==0,result.stderr
        replay,_=verify_run(destination,'milestone5');identical=[]
        assert (destination/'reports/decisions/m5_backtest_configuration.json').read_bytes()==frozen
        for relative in record['artifacts']:
            if relative=='reports/m5_experiment.json':continue
            assert (replay/relative).read_bytes()==(original/relative).read_bytes(),relative
            identical.append(relative)
        result=dict(status='passed',exit_code=result.returncode,byte_identical_count=len(identical),identical_artifacts=identical,
                    frozen_configuration_unchanged=True,temporary_root_retained=False,
                    method='same source; separate output root with copies of all verified upstream bundles; no downloads/refitting/optimisation')
        (ROOT/'audit/milestone5_replay_results.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))


if __name__=='__main__':main()
