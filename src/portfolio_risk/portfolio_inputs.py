"""Verified allocation inputs with future realised outcomes excluded at the boundary."""
from dataclasses import dataclass
from io import BytesIO,StringIO
from pathlib import Path
import csv,json,hashlib
import numpy as np
import pandas as pd
from .publication import verify_run,sha256
from .data import load_verified_prices
from .forecasting import evaluation_blocks
from .panel_validation import market_sessions,PERIODS
from .portfolio_math import ASSETS,MODELS,WINDOW,validate_history

EXANTE_COLUMNS=('period','forecast_date','target_start_date','horizon_end_date','etf','model','predicted_variance')


@dataclass(frozen=True)
class OriginInputs:
    """Only a known historical window, model variances and known calendar dates."""
    period: str
    forecast_date: pd.Timestamp
    target_start_date: pd.Timestamp
    horizon_end_date: pd.Timestamp
    historical_returns: pd.DataFrame
    forecast_variances: pd.DataFrame


def validate_origin_packet(packet: OriginInputs) -> None:
    """Check calendar metadata independently of any future observed outcomes."""
    validate_history(packet.historical_returns,packet.forecast_date)
    dates=market_sessions()
    if packet.forecast_date not in dates or packet.period not in PERIODS:
        raise ValueError("Invalid allocation origin/period.")
    position=dates.get_loc(packet.forecast_date)
    if (position+21>=len(dates) or packet.target_start_date!=dates[position+1]
            or packet.horizon_end_date!=dates[position+21]):
        raise ValueError("Allocation horizon must be exactly the next 21 exchange sessions.")
    start,end=PERIODS[packet.period]
    if not (pd.Timestamp(start)<=packet.target_start_date<=packet.horizon_end_date<pd.Timestamp(end)):
        raise ValueError("Allocation target must be wholly inside its declared period.")


def read_exante_forecasts(content: bytes) -> pd.DataFrame:
    """Select ex-ante columns at CSV parse time; never parse realised target values."""
    header=next(csv.reader(StringIO(content.decode('utf-8-sig'))),[])
    if len(header)!=len(set(header)) or not set(EXANTE_COLUMNS).issubset(header):
        raise ValueError('Forecast CSV requires unique ex-ante columns.')
    return pd.read_csv(BytesIO(content),usecols=list(EXANTE_COLUMNS),float_precision='round_trip',
                       parse_dates=['forecast_date','target_start_date','horizon_end_date']).loc[:,list(EXANTE_COLUMNS)]


def validate_exante_forecasts(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Require the exact M2/M3 block/model/asset grid, without any future targets."""
    if list(frame.columns)!=list(EXANTE_COLUMNS) or frame.empty or frame.isna().any().any():
        raise ValueError('Only complete ex-ante forecast columns are permitted.')
    for name in ['period','etf','model']:
        if not frame[name].map(lambda v:isinstance(v,str) and bool(v.strip()) and v==v.strip()).all():
            raise ValueError('Invalid forecast identifiers.')
    for name in ['forecast_date','target_start_date','horizon_end_date']:
        dates=pd.DatetimeIndex(frame[name])
        if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):
            raise ValueError('Forecast dates must be valid session labels.')
    if not pd.api.types.is_numeric_dtype(frame.predicted_variance) or pd.api.types.is_bool_dtype(frame.predicted_variance):
        raise ValueError('Forecast variances must be numeric.')
    values=frame.predicted_variance.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values<=0).any():raise ValueError('Forecast variances must be finite and positive.')
    keys=list(EXANTE_COLUMNS[:-1])
    if frame.duplicated(keys).any():raise ValueError('Duplicate ex-ante forecast records.')
    expected=[]
    for b in evaluation_blocks(sessions).itertuples(index=False):
        for etf in ASSETS:
            for model in MODELS:
                expected.append((b.period,b.forecast_date,b.target_start_date,b.horizon_end_date,etf,model))
    actual=list(frame[keys].itertuples(index=False,name=None))
    if len(actual)!=len(expected) or set(actual)!=set(expected):
        raise ValueError('Incomplete/invalid forecast grid: require identical verified origins, horizons, four ETFs and four models.')
    return frame


def make_origin_inputs(returns: pd.DataFrame, forecasts: pd.DataFrame) -> tuple[OriginInputs,...]:
    """Produce origin-specific packets so allocation code cannot see later returns."""
    if list(returns.columns)!=list(ASSETS):raise ValueError('Return ETF order mismatch.')
    forecasts=validate_exante_forecasts(forecasts,returns.index)
    packets=[]
    for b in evaluation_blocks(returns.index).itertuples(index=False):
        history=returns.iloc[:b.first].tail(WINDOW).copy()
        validate_history(history,b.forecast_date)
        selected=forecasts[(forecasts.period==b.period)&(forecasts.forecast_date==b.forecast_date)]
        variances=selected.pivot(index='model',columns='etf',values='predicted_variance').loc[list(MODELS),list(ASSETS)].copy()
        packets.append(OriginInputs(b.period,b.forecast_date,b.target_start_date,b.horizon_end_date,history,variances))
    return tuple(packets)


def load_origin_inputs(root: Path) -> tuple[tuple[OriginInputs,...],dict]:
    """Read canonical completed bundles, bind source inputs, return no realised targets."""
    bundles={};records={}
    for pipeline in ['milestone1','milestone2','milestone3_v2']:
        bundles[pipeline],records[pipeline]=verify_run(root,pipeline)
    raw,quality=load_verified_prices(root)
    raw_hash=sha256(root/'data/raw/etf_prices.csv')
    content=(bundles['milestone1']/'data/processed/daily_returns.csv').read_bytes()
    returns=pd.read_csv(BytesIO(content),index_col=0,parse_dates=True)
    expected=raw.to_numpy()[1:]/raw.to_numpy()[:-1]-1
    if (not returns.index.equals(raw.index[1:]) or list(returns.columns)!=list(raw.columns)
            or not np.isfinite(returns.to_numpy()).all()
            or not np.allclose(returns.to_numpy(),expected,rtol=1e-10,atol=1e-12)):
        raise ValueError('Canonical returns do not match the verified raw price panel.')
    returns_hash=hashlib.sha256(content).hexdigest()
    baseline_bytes=(bundles['milestone2']/'reports/volatility_forecasts.csv').read_bytes()
    baseline_hash=hashlib.sha256(baseline_bytes).hexdigest()
    baseline_manifest=json.loads((bundles['milestone2']/'reports/volatility_experiment.json').read_text())
    ml_manifest=json.loads((bundles['milestone3_v2']/'reports/ml_v2_experiment.json').read_text())
    for manifest in (baseline_manifest,ml_manifest):
        if manifest.get('raw_prices_sha256')!=raw_hash or manifest.get('returns_sha256')!=returns_hash:
            raise ValueError('Canonical forecast bundles and historical inputs have different provenance.')
    if ml_manifest.get('baseline_sha256')!=baseline_hash:
        raise ValueError('ML consolidated baseline forecasts do not match verified M2 outputs.')
    ml_content=(bundles['milestone3_v2']/'reports/ml_v2_all_model_forecasts.csv').read_bytes()
    forecasts=read_exante_forecasts(ml_content)
    baseline=read_exante_forecasts(baseline_bytes)
    keys=list(EXANTE_COLUMNS[:-1])
    left=forecasts[forecasts.model!='XGBoost-SquaredError-v2'].sort_values(keys).reset_index(drop=True)
    right=baseline.sort_values(keys).reset_index(drop=True)
    if not left[keys].equals(right[keys]) or not np.array_equal(left.predicted_variance,right.predicted_variance):
        raise ValueError('Consolidated forecast values differ from the verified canonical baselines.')
    provenance=dict(raw_prices_sha256=raw_hash,returns_sha256=returns_hash,
                    forecast_panel_sha256=hashlib.sha256(ml_content).hexdigest(),quality=quality,
                    canonical_bundles={key:str(path.relative_to(root)) for key,path in bundles.items()},
                    completion_sha256={key:sha256(path/'completion.json') for key,path in bundles.items()})
    return make_origin_inputs(returns.loc[:,list(ASSETS)],forecasts),provenance
