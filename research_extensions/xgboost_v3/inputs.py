"""Read-only verification of preserved legacy experiments and baseline lineage."""
from io import BytesIO
from pathlib import Path
import json,numpy as np,pandas as pd
from portfolio_risk.publication import verify_run,source_identity,sha256
from portfolio_risk.data import load_verified_prices
from portfolio_risk.forecasting import evaluation_blocks
from portfolio_risk.panel_validation import validate_panel
from .specification import ASSETS,BENCHMARKS,PHASES

DATES=['forecast_date','target_start_date','horizon_end_date']
KEYS=['period','etf',*DATES]
FORECAST_COLUMNS=[*KEYS,'model','predicted_variance','realised_variance']


def phase_schedule(index: pd.DatetimeIndex) -> pd.DataFrame:
    blocks=evaluation_blocks(index).copy();validation=blocks[blocks.period=='validation'];test=blocks[blocks.period=='test']
    if len(validation)!=36 or len(test)!=68:raise ValueError('V3 requires the existing 36 validation/68 test blocks.')
    blocks['phase']=['development']*24+['confirmation']*12+['test']*68
    return blocks


def validate_complete(frame: pd.DataFrame,blocks: pd.DataFrame,models: tuple[str,...],sessions: pd.DatetimeIndex) -> pd.DataFrame:
    clean=validate_panel(frame,models,sessions)
    expected={(b.period,e,b.forecast_date,b.target_start_date,b.horizon_end_date,m)
              for b in blocks.itertuples(index=False) for e in ASSETS for m in models}
    cols=[*KEYS,'model'];actual=set(clean[cols].itertuples(index=False,name=None))
    if len(clean)!=len(expected) or actual!=expected:raise ValueError('Incomplete or unexpected ETF/model/origin comparison grid.')
    phase=dict(zip(blocks.forecast_date,blocks.phase))
    if 'phase' in clean and not clean.phase.eq(clean.forecast_date.map(phase)).all():raise ValueError('Chronological phase mismatch.')
    clean['phase']=clean.forecast_date.map(phase)
    return clean


def load_inputs(root: Path) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,dict]:
    bundles={};completion={}
    for name in ['milestone1','milestone2','milestone3_v2','milestone4','milestone5']:
        bundles[name],_=verify_run(root,name);completion[name]=sha256(bundles[name]/'completion.json')
    raw,quality=load_verified_prices(root)
    content=(bundles['milestone1']/'data/processed/daily_returns.csv').read_bytes()
    # Preserve M2/v2's numeric parser convention; hash the original canonical bytes.
    returns=pd.read_csv(BytesIO(content),index_col=0,parse_dates=True)
    expected=raw.to_numpy()[1:]/raw.to_numpy()[:-1]-1
    if (list(returns.columns)!=list(raw.columns) or not returns.index.equals(raw.index[1:])
            or not np.isfinite(returns.to_numpy()).all() or not np.allclose(returns,expected,rtol=1e-10,atol=1e-12)):
        raise ValueError('Canonical return panel does not match verified raw prices.')
    provenance=dict(raw_prices_sha256=sha256(root/'data/raw/etf_prices.csv'),
                    returns_sha256=sha256(bundles['milestone1']/'data/processed/daily_returns.csv'))
    for name in ['milestone2','milestone3_v2']:
        file='volatility_experiment.json' if name=='milestone2' else 'ml_v2_experiment.json'
        manifest=json.loads((bundles[name]/'reports'/file).read_text())
        if any(manifest.get(key)!=value for key,value in provenance.items()):raise ValueError('Forecast input lineage mismatch.')
    for short,pipeline,field in [('m4_portfolio','milestone4','configuration_sha256'),('m5_backtest','milestone5','frozen_configuration_sha256')]:
        path=root/f'reports/decisions/{short}_configuration.json';prefix=short[:2]
        manifest=json.loads((bundles[pipeline]/f'reports/{prefix}_experiment.json').read_text())
        if (not path.with_suffix('.sha256').is_file() or sha256(path)!=path.with_suffix('.sha256').read_text().strip()
                or sha256(path)!=manifest.get(field) or path.read_bytes()!=(bundles[pipeline]/f'reports/{short}_configuration.json').read_bytes()):
            raise ValueError('Legacy portfolio/backtest frozen integrity mismatch.')
        if pipeline=='milestone5' and json.loads(path.read_text())['source_identity']!=source_identity():
            raise ValueError('Legacy source differs from its M5 freeze. V3 must not bypass that check.')
    decision=root/'reports/decisions/ml_v2_frozen_configuration.json'
    mlmanifest=json.loads((bundles['milestone3_v2']/'reports/ml_v2_experiment.json').read_text())
    if (decision.read_bytes()!=(bundles['milestone3_v2']/'reports/ml_v2_frozen_configuration.json').read_bytes()
            or sha256(decision)!=mlmanifest['frozen_configuration_sha256']):raise ValueError('V2 freeze mismatch.')
    archive=root/'research_archive/log_target_v1_2026-10-30';archive_manifest=json.loads((archive/'archive_manifest.json').read_text())
    for name,digest in archive_manifest['sha256'].items():
        if sha256(archive/name)!=digest:raise ValueError('Original archive checksum mismatch: '+name)
        if name.startswith('reports/ml_') or (name.startswith('reports/figures/') and Path(name).name.startswith(('08','09','10'))):
            if sha256(root/name)!=digest:raise ValueError('Original log experiment changed: '+name)
    basepath=bundles['milestone3_v2']/'reports/ml_v2_all_model_forecasts.csv'
    baseline=pd.read_csv(basepath,parse_dates=DATES,float_precision='round_trip')
    blocks=phase_schedule(returns.index)
    baseline=validate_complete(baseline,blocks,BENCHMARKS,returns.index)
    for b in blocks.itertuples(index=False):
        for etf in ASSETS:
            rv=float(np.mean(returns[etf].iloc[b.first:b.stop].to_numpy()**2))
            values=baseline[(baseline.forecast_date==b.forecast_date)&(baseline.etf==etf)].realised_variance
            if not np.array_equal(values.to_numpy(),np.full(4,rv)):raise ValueError('Baseline realised targets differ from exact verified return windows.')
    basebytes=bundles['milestone2']/'reports/volatility_forecasts.csv'
    if mlmanifest['baseline_sha256']!=sha256(basebytes):raise ValueError('V2 baseline digest mismatch.')
    m2=pd.read_csv(basebytes,parse_dates=DATES,float_precision='round_trip')
    left=baseline[baseline.model!='XGBoost-SquaredError-v2'][FORECAST_COLUMNS].sort_values([*KEYS,'model']).reset_index(drop=True)
    right=m2[FORECAST_COLUMNS].sort_values([*KEYS,'model']).reset_index(drop=True)
    if not left.equals(right):raise ValueError('Consolidated baseline values differ from canonical M2.')
    provenance.update(baseline_panel_sha256=sha256(basepath),v2_configuration_sha256=sha256(decision),
                      canonical_bundles={key:str(value.relative_to(root)) for key,value in bundles.items()},
                      completion_sha256=completion,archive_manifest_sha256=sha256(archive/'archive_manifest.json'),
                      quality=quality)
    return returns.loc[:,list(ASSETS)],baseline,blocks,provenance
