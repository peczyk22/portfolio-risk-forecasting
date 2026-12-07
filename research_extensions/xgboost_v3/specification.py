"""Prespecified candidates and integrity records, separate from legacy source freezes."""
from datetime import datetime,timezone
from importlib.metadata import version
from pathlib import Path
import hashlib,json
from portfolio_risk.publication import source_identity,sha256
from portfolio_risk.ml_features import FEATURES

MODEL='XGBoost-Tuned-v3'
ASSETS=('SPY','TLT','GLD','VNQ')
BENCHMARKS=('Historical252','EWMA094','GARCH11','XGBoost-SquaredError-v2')
MODELS=(*BENCHMARKS,MODEL)
COMMON=dict(objective='reg:squarederror',reg_lambda=10.,reg_alpha=.1,tree_method='hist',device='cpu',
            random_state=42,n_jobs=1,max_bin=256,verbosity=0,importance_type='gain')
CANDIDATES={name:dict(COMMON,max_depth=depth,n_estimators=trees,learning_rate=rate,
                      min_child_weight=child,subsample=sub,colsample_bytree=cols)
            for name,depth,trees,rate,child,sub,cols in [
                ('A',2,100,.05,20,1.,1.),('B',3,100,.05,20,1.,1.),
                ('C',2,250,.03,20,1.,1.),('D',3,250,.03,20,1.,1.),
                ('E',2,150,.05,10,1.,1.),('F',3,150,.05,10,1.,1.),
                ('G',2,200,.05,20,.8,.8),('H',3,200,.05,20,.8,.8)]}
PHASES=('development','confirmation','test')
PROTOCOL=dict(experiment=MODEL,assets=list(ASSETS),candidates=CANDIDATES,features=list(FEATURES),
              target='mean next 21 decimal squared returns',training='RV*10000, predict/10000; no nonlinear transform',
              early_stopping=False,training_information='prefix ending at origin; label end <= origin; expanding daily labels',
              subdivision='first 24 of 36 original validation blocks development; final 12 confirmation; all 68 test blocks unchanged',
              selection='one shared configuration: mean of four ETF-specific development QLIKE averages, lower is better',
              tie_break='exact QLIKE tie: fewer trees, smaller max_depth, candidate alphabetical order',
              failure_policy='all expected candidate attempts retained; any failed development row invalidates the whole candidate; selected-phase failures abort without fallback',
              benchmarks=list(BENCHMARKS),metrics=['QLIKE=log(f)+y/f','MSE','MAE','bias=f-y','mean variance calibration and ratio of means'],
              inference=dict(comparators=['XGBoost-SquaredError-v2','GARCH11'],hac_lags=3,
                             family='10 comparisons per phase: four ETFs plus their within-block equal-ETF mean, for each of two comparators',
                             correction='Bonferroni, family size 10; unadjusted normal 95% and family normal 99.5% intervals',
                             interpretation='test primary exploratory; confirmation secondary; development post-selection descriptive'),
              regimes='ex-post realised annualised volatility sqrt(252*RV)>=20% high, otherwise low; never a selection input',
              importance='normalized split gain averaged by ETF and phase, selected model only; correlated, noncausal',
              scope='forecasting only; no portfolio optimisation/backtest; prior baseline/v2 test outcomes inspected',
              benchmark_selection_limit='v2 per-ETF depths were selected using all 36 validation blocks, including the later 12; confirmation is not historically untouched',
              evaluation_policy='fit each production phase once; verified checkpoints reused on resume; completed experiment reruns verify without refitting')


def code_identity() -> dict:
    folder=Path(__file__).resolve().parent
    hashes={p.name:sha256(p) for p in sorted(folder.glob('*.py'))}
    return dict(legacy_source=source_identity(),extension_files=hashes,
                extension_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                versions={p:version(p) for p in ['xgboost','numpy','pandas','scipy','scikit-learn','exchange_calendars']})


def seal(path: Path,specification: dict) -> str:
    """Exclusive local decision + digest; identical reruns never rewrite the timestamp."""
    path.parent.mkdir(parents=True,exist_ok=True);sidecar=path.with_suffix('.sha256')
    if path.exists():
        if not sidecar.is_file() or sha256(path)!=sidecar.read_text().strip():raise ValueError('Frozen V3 checksum mismatch.')
        if json.loads(path.read_text()).get('specification')!=specification:raise ValueError('Frozen V3 specification differs; no overwrite or retuning is allowed.')
    else:
        record=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),specification=specification)
        with path.open('x') as stream:json.dump(record,stream,indent=2,allow_nan=False);stream.write('\n')
        with sidecar.open('x') as stream:stream.write(sha256(path)+'\n')
    return sha256(path)
