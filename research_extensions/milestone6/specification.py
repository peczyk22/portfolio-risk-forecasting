"""Fixed user scenarios and source/configuration seals; no model fitting or trading."""
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
import hashlib,json
from portfolio_risk.publication import sha256,source_identity

ASSETS=('SPY','TLT','GLD','VNQ')
EXPOSURES=(*ASSETS,'CASH')
STRATEGIES=('EqualWeight','InverseHistoricalVolatility','Historical252MinVariance',
            'EWMAMinVariance','GARCHMinVariance','XGBoostMinVariance')
MODELS=('Historical252','EWMA094','GARCH11','XGBoost-SquaredError-v2')
WINDOWS={'H1':dict(name='COVID-19 market shock',start='2020-02-20',end='2020-04-30'),
         'H2':dict(name='2022 inflation and interest-rate shock',start='2022-01-03',end='2022-12-30')}
SHOCKS={'S1':dict(name='Equity-led crash',returns=[-.20,.05,.03,-.25]),
        'S2':dict(name='Inflation and rates selloff',returns=[-.15,-.20,-.05,-.22]),
        'S3':dict(name='Broad liquidity selloff',returns=[-.25,-.12,-.10,-.30])}
SNAPSHOT_RULES=('2019-12-01','2021-12-01','2024-12-01')
MULTIPLIERS=(1.,1.5,2.)
BLENDS=(0.,.5,1.)
PIPELINE='milestone6'
PROTOCOL=dict(scope='separate stress analysis; no refits, optimisation, new trades or v3 portfolio substitution',
              assets=list(ASSETS),strategies=list(STRATEGIES),historical_cost_bps=10,
              historical_windows=WINDOWS,hypothetical_shocks=SHOCKS,
              snapshot_rule='first existing M4 forecast origin on/after each threshold; must exist in M5 daily sessions',
              snapshot_thresholds=list(SNAPSHOT_RULES),exposure='actual M5 primary-10bp post-close ETF holdings plus saved cash; retain drift, no cap imposed between trades',
              hypothetical='standalone next-session shock, cash return zero, no transactions or extra costs; original wealth not altered',
              hypothetical_accounting='signed ETF/cash return and dollar P&L; positive loss=max(-return,0); postshock weights from marked holdings; bankruptcy explicitly undefined weights',
              covariance_models=list(MODELS),volatility_multipliers=list(MULTIPLIERS),correlation_blends=list(BLENDS),
              equicorrelation=.8,original_correlation='existing M4 shrunk correlation, no second shrinkage',
              covariance='diag(m*sqrt(v)) @ ((1-a)*C_original+a*C_equicorrelation) @ diag(m*sqrt(v))',
              risk_exposure='same actual snapshot weights for every covariance model/grid point; cash variance/covariance zero; never use hypothetical postshock weights here',
              annualisation=252,matrix_tolerance=dict(symmetry_relative=1e-12,psd_relative=1e-10),
              historical_metrics=['window compounded net return','window-rebased maximum drawdown including starting capital',
                                  'sample daily std ddof=1 times sqrt252','largest single-day positive loss',
                                  'empirical inverse-CDF VaR95/99 and exact fractional-tail ES95/99 with tail mass',
                                  'original M5 executions, two-sided/half-notional turnover, fees and fees/window starting wealth'],
              recovery_time='not computed; no invented recovery reference or postwindow observations',
              diversification='U=sum(ETF weight*stressed daily ETF std); DR=U/portfolio std; volatility reduction=1-portfolio std/U; explicit zero-denominator flags',
              contributions='ETF variance RC=w*(Sigma@w), plus zero cash RC; percentages only at positive variance; negative hedging RC retained',
              comparisons='all six, identical dates/shocks; compare with unchanged M5 validation/test context; extrema only over frozen grid with case identifiers',
              inference='descriptive only; no scenario probabilities, significance tests, confidence levels or probability-weighted scenario averages',
              limits='historical crises retrospective; synthetic losses not forecasts; covariance volatility not deterministic loss; 0.80 can reduce originally higher correlations')


def code_identity():
    folder=Path(__file__).resolve().parent
    files={p.name:sha256(p) for p in sorted(folder.glob('*.py'))}
    return dict(legacy_source=source_identity(),extension_files=files,
                extension_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                versions={p:version(p) for p in ['numpy','pandas','scipy','matplotlib','exchange_calendars']})


def seal(path: Path,specification: dict):
    path.parent.mkdir(parents=True,exist_ok=True);digest=path.with_suffix('.sha256')
    if path.exists():
        if not digest.is_file() or digest.read_text().strip()!=sha256(path):raise ValueError('Frozen M6 checksum mismatch.')
        if json.loads(path.read_text()).get('specification')!=specification:raise ValueError('Frozen M6 protocol/source/input differs; preserve it and declare a separate study.')
    else:
        with path.open('x') as stream:
            json.dump(dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),specification=specification),stream,indent=2,allow_nan=False);stream.write('\n')
        with digest.open('x') as stream:stream.write(sha256(path)+'\n')
    return sha256(path)
