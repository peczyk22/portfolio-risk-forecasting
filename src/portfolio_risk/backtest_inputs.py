"""Read unchanged targets and returns only from verified canonical research bundles."""
from io import BytesIO
from pathlib import Path
import csv,hashlib,json
import numpy as np
import pandas as pd
from .portfolio_inputs import load_origin_inputs
from .portfolio_allocation import PROTOCOL as PORTFOLIO_PROTOCOL
from .portfolio_math import ASSETS,MODELS,STRATEGIES
from .forecasting import evaluation_blocks
from .publication import verify_run,sha256
from .backtest_engine import target_vector

TARGET_COLUMNS=['period','forecast_date','target_start_date','horizon_end_date','strategy','etf','weight']
DATES=['forecast_date','target_start_date','horizon_end_date']


def validate_targets(targets: pd.DataFrame,blocks: pd.DataFrame) -> None:
    if list(targets.columns)!=TARGET_COLUMNS or targets.empty or targets.isna().any().any():
        raise ValueError('Require a complete, exclusively identified target allocation panel.')
    for c in DATES:
        if (not pd.api.types.is_datetime64_any_dtype(targets[c]) or targets[c].dt.tz is not None
                or not targets[c].equals(targets[c].dt.normalize())):
            raise ValueError('Target dates must be typed, normalized session dates.')
    if (not pd.api.types.is_numeric_dtype(targets.weight) or pd.api.types.is_bool_dtype(targets.weight)
            or not np.isfinite(targets.weight).all()):raise ValueError('Weights must be finite numeric values.')
    keys=TARGET_COLUMNS[:-1]
    if targets.duplicated(keys).any():raise ValueError('Duplicate target allocations.')
    expected={(b.period,b.forecast_date,b.target_start_date,b.horizon_end_date,s,e)
              for b in blocks.itertuples(index=False) for s in STRATEGIES for e in ASSETS}
    actual=set(targets[keys].itertuples(index=False,name=None))
    if len(targets)!=len(expected) or actual!=expected:
        raise ValueError('Targets must match every existing origin/horizon, six strategies and four ETFs.')
    for _,g in targets.groupby(['forecast_date','strategy'],sort=False):
        target_vector(g.set_index('etf').loc[list(ASSETS),'weight'])


def load_backtest_inputs(root: Path) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,dict]:
    """Verify lineage without constructing a single new allocation or strategy return."""
    packets,provenance=load_origin_inputs(root)  # input validation only; no optimisation/refitting
    bundle,completion=verify_run(root,'milestone4')
    manifest=json.loads((bundle/'reports/m4_experiment.json').read_text())
    config_path=root/'reports/decisions/m4_portfolio_configuration.json'
    if (not config_path.is_file() or not config_path.with_suffix('.sha256').is_file()
            or sha256(config_path)!=config_path.with_suffix('.sha256').read_text().strip()
            or sha256(config_path)!=manifest.get('configuration_sha256')
            or config_path.read_bytes()!=(bundle/'reports/m4_portfolio_configuration.json').read_bytes()):
        raise ValueError('Milestone 4 frozen configuration integrity mismatch.')
    config=json.loads(config_path.read_text())
    if config.get('specification')!=dict(protocol=PORTFOLIO_PROTOCOL,input_provenance=provenance):
        raise ValueError('Milestone 4 frozen settings or verified input lineage differ.')
    returns_bundle,_=verify_run(root,'milestone1')
    content=(returns_bundle/'data/processed/daily_returns.csv').read_bytes()
    returns=pd.read_csv(BytesIO(content),index_col=0,parse_dates=True,float_precision='round_trip').loc[:,list(ASSETS)]
    blocks=evaluation_blocks(returns.index)
    target_bytes=(bundle/'reports/m4_target_weights.csv').read_bytes()
    header=next(csv.reader(target_bytes.decode().splitlines()))
    if len(header)!=len(set(header)):raise ValueError('Duplicate target CSV columns.')
    targets=pd.read_csv(BytesIO(target_bytes),usecols=TARGET_COLUMNS,parse_dates=DATES,float_precision='round_trip')[TARGET_COLUMNS]
    validate_targets(targets,blocks)
    if len(packets)!=len(blocks) or len(blocks)!=104:raise ValueError('Existing research requires all 104 origins.')
    # Predicted risk is for diagnostics only, never an engine instruction or selection input.
    predicted=pd.read_csv(bundle/'reports/m4_predicted_risk.csv',parse_dates=DATES,float_precision='round_trip')
    risk_keys=['period',*DATES,'strategy','risk_model']
    expected={(b.period,b.forecast_date,b.target_start_date,b.horizon_end_date,s,m)
              for b in blocks.itertuples(index=False) for s in STRATEGIES for m in MODELS}
    if (predicted[risk_keys].isna().any().any() or predicted.duplicated(risk_keys).any()
            or len(predicted)!=len(expected) or set(predicted[risk_keys].itertuples(index=False,name=None))!=expected
            or not np.isfinite(predicted.daily_variance).all() or (predicted.daily_variance<=0).any()):
        raise ValueError('Incomplete/invalid canonical predicted-risk panel.')
    provenance=dict(**provenance,milestone4_bundle=str(bundle.relative_to(root)),
                    milestone4_completion_sha256=sha256(bundle/'completion.json'),
                    milestone4_configuration_sha256=sha256(config_path),
                    target_weights_sha256=hashlib.sha256(target_bytes).hexdigest(),
                    predicted_risk_sha256=sha256(bundle/'reports/m4_predicted_risk.csv'),
                    schedule=blocks[['period',*DATES]].astype(str).to_dict('records'))
    return returns,targets,predicted,provenance
