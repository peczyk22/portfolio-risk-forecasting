"""Reproduce frozen log-target v1 using its archived source in a scratch root."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile
root=Path(__file__).resolve().parents[1]
archive=root/'research_archive/log_target_v1_2026-10-30'
manifest=json.loads((archive/'archive_manifest.json').read_text())
for name,digest in manifest['sha256'].items():assert hashlib.sha256((archive/name).read_bytes()).hexdigest()==digest,name
scratch=Path(tempfile.mkdtemp(prefix='original-log-target-reproduction-',dir='/tmp'))
for directory in ['data','reports']:shutil.copytree(archive/directory,scratch/directory)
env=dict(os.environ,PYTHONPATH=str(archive/'src'),PYTHONDONTWRITEBYTECODE='1',
         MPLCONFIGDIR=str(root/'.cache/matplotlib'))
with (root/'audit/original_v1_reproduction.log').open('w') as stream:
    process=subprocess.run([sys.executable,'-m','portfolio_risk','forecast-ml','--root',str(scratch)],
                           cwd=scratch,env=env,stdout=stream,stderr=subprocess.STDOUT)
assert process.returncode==0,'See audit/original_v1_reproduction.log'
names=['ml_forecasts.csv','ml_model_comparison.csv','ml_qlike_differences.csv','ml_qlike_uncertainty.csv',
       'ml_validation_selection.csv','ml_training_audit.csv','ml_frozen_configuration.json']
checks={name:(archive/'reports'/name).read_bytes()==(scratch/'reports'/name).read_bytes() for name in names}
assert all(checks.values()),checks
for name,digest in manifest['sha256'].items():assert hashlib.sha256((archive/name).read_bytes()).hexdigest()==digest,name
(root/'audit/original_v1_reproduction.json').write_text(json.dumps({'scratch_root':str(scratch),'exit_code':0,
 'archived_files_verified':len(manifest['sha256']),'byte_identical':checks},indent=2)+'\n')
print('Original log-target v1 reproduced from archived source; all seven key artifacts byte-identical.')
