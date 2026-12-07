"""Strict forecast-panel contracts against an explicit trading-session schedule."""
from functools import lru_cache
import numpy as np
import pandas as pd
import exchange_calendars as xcals
from .data import TICKERS

PERIODS = {'validation': ('2018-01-01','2021-01-01'), 'test': ('2021-01-01','2026-10-01')}
KEYS = ['period','etf','forecast_date','target_start_date','horizon_end_date']


@lru_cache(maxsize=1)
def market_sessions() -> pd.DatetimeIndex:
    """Verified-data calendar bounds; public comparisons default to XNYS sessions."""
    index=xcals.get_calendar('XNYS',start='2010-01-01',end='2026-10-01').sessions
    return index[index<'2026-10-01']


def validate_panel(forecasts: pd.DataFrame, models: tuple[str,...],
                   sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Reject malformed rows before groupby can drop them; validate disjoint blocks.

    An explicit sessions index is intended for already verified datasets or declared
    synthetic unit schedules. Otherwise the actual XNYS schedule is used.
    Subsets of complete preset blocks are permitted; within each period/ETF the
    same block must be present for every required model.
    """
    required=KEYS+['model','predicted_variance','realised_variance']
    if forecasts.empty or not set(required).issubset(forecasts.columns):
        raise ValueError('Nonempty forecast panel with all identifiers, dates and targets required.')
    frame=forecasts.copy()
    if frame[required].isna().any().any():
        raise ValueError('Missing identifiers, dates, forecasts or targets in panel.')
    for name in ['period','etf','model']:
        if not frame[name].map(lambda v:isinstance(v,str) and bool(v.strip()) and v==v.strip()).all():
            raise ValueError(f'Invalid {name} identifiers.')
    if not set(frame.period).issubset(PERIODS) or set(frame.model)!=set(models):
        raise ValueError('All required models and valid periods must match identical evaluation blocks.')
    if not set(frame.etf).issubset(TICKERS):
        raise ValueError('Unknown ETF identifiers in forecast panel.')
    for name in ['forecast_date','target_start_date','horizon_end_date']:
        try:
            dates=pd.DatetimeIndex(pd.to_datetime(frame[name],errors='raise'))
        except (TypeError,ValueError) as exc:
            raise ValueError(f'Invalid {name} dates.') from exc
        if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):
            raise ValueError(f'{name} must contain timezone-naive session dates.')
        frame[name]=dates
    if frame.duplicated(['period','etf','forecast_date','model']).any():
        raise ValueError('Forecast records must be unique by origin/ETF/model.')
    index=market_sessions() if sessions is None else sessions
    if (not isinstance(index,pd.DatetimeIndex) or index.hasnans or index.has_duplicates
            or index.tz is not None or not index.is_monotonic_increasing or not index.equals(index.normalize())):
        raise ValueError('Require a valid verified trading-session schedule.')
    expected=set()
    for period,(start,end) in PERIODS.items():
        positions=np.flatnonzero((index>=start)&(index<end))
        for offset in range(0,len(positions)-20,21):
            first=int(positions[offset]);last=int(positions[offset+20])
            if first==0:continue
            expected.add((period,index[first-1],index[first],index[last]))
    actual=frame[['period','forecast_date','target_start_date','horizon_end_date']].drop_duplicates()
    if any(tuple(row) not in expected for row in actual.itertuples(index=False,name=None)):
        raise ValueError('Forecast dates/horizons must match identical complete non-overlapping 21-session period blocks.')
    for name in ['predicted_variance','realised_variance']:
        if not pd.api.types.is_numeric_dtype(frame[name]) or pd.api.types.is_bool_dtype(frame[name]):
            raise ValueError('Variance columns must contain numeric quantities, not strings or booleans.')
    numeric=frame[['predicted_variance','realised_variance']].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric[:,0]<=0).any() or (numeric[:,1]<0).any():
        raise ValueError('Require finite positive variance forecasts and nonnegative realised targets.')
    for _,group in frame.groupby(KEYS,dropna=False):
        if len(group)!=len(models) or set(group.model)!=set(models) or group.realised_variance.nunique(dropna=False)!=1:
            raise ValueError('Every model must have identical origins, horizons and realised targets.')
    return frame
