"""Command-line entry point for historical analysis and volatility forecasting."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
from .data import obtain_prices, load_verified_prices
from .publication import staged_run, publish_run
from .risk import (simple_returns, portfolio_returns, summary_table,
                   covariance_correlation, rolling_volatility, cumulative_wealth, drawdown)


def main() -> None:
    """Download/analyse prices or run the separate walk-forward forecast experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "analyse", "run", "forecast", "forecast-ml", "allocate", "backtest"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--csv", type=Path, help="Local adjusted Close CSV: Date plus ten ticker columns")
    parser.add_argument("--source", help="Local CSV origin and attestation of split/dividend adjustment")
    parser.add_argument("--tickers", nargs="+", default=None, help="Forecast ETFs (default SPY TLT GLD VNQ)")
    args = parser.parse_args()
    try:
        if args.command == "backtest":
            if args.tickers or args.csv or args.source:
                raise ValueError("Milestone 5 requires the frozen universe and canonical inputs; omit --tickers/--csv/--source.")
            cache=args.root/".cache/matplotlib"
            cache.mkdir(parents=True,exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR",str(cache.resolve()))
            from .backtesting import run_backtest
            run_backtest(args.root)
            return
        if args.command == "allocate":
            if args.tickers:
                raise ValueError("Milestone 4 uses the frozen four-ETF protocol; omit --tickers.")
            cache=args.root/".cache/matplotlib"
            cache.mkdir(parents=True,exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR",str(cache.resolve()))
            from .portfolio_allocation import run_portfolios
            run_portfolios(args.root)
            return
        if args.command == "forecast-ml":
            cache = args.root / ".cache/matplotlib"
            cache.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
            if args.tickers:
                raise ValueError("Milestone 3 currently fixes the four-ETF protocol; omit --tickers.")
            from .ml_forecasting import run_ml
            run_ml(args.root)
            return
        if args.command == "forecast":
            cache = args.root / ".cache/matplotlib"
            cache.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
            from .forecasting import run_forecasting, ETFS
            run_forecasting(args.root, tuple(args.tickers) if args.tickers else ETFS)
            return
        if args.command in {"download", "run"}:
            prices = obtain_prices(args.root, args.csv, args.source)
            print(f"Validated {len(prices)} prices per ETF; saved raw CSV and provenance.")
        if args.command == "download":
            return
        # Both run and analyse consume the exact persisted, checksum-verified data.
        prices, _ = load_verified_prices(args.root)
        returns = simple_returns(prices)
        portfolio = portfolio_returns(returns, np.full(returns.shape[1], .1))
        with staged_run(args.root,"milestone1") as stage:
            processed = stage / "data/processed"
            reports = stage / "reports"
            processed.mkdir(parents=True, exist_ok=True)
            reports.mkdir(parents=True, exist_ok=True)
            returns.to_csv(processed / "daily_returns.csv")
            portfolio.to_csv(processed / "portfolio_returns.csv")
            wealth = cumulative_wealth(portfolio)
            # Include initial capital at the first price date before any return occurs.
            import pandas as pd
            wealth = pd.concat([pd.Series([1.0], index=prices.index[:1]), wealth]).rename("wealth")
            wealth.to_csv(processed / "portfolio_wealth.csv", index_label="Date")
            drawdown(portfolio).to_csv(processed / "portfolio_drawdown.csv", header=["drawdown"])
            rolling_volatility(returns).to_csv(processed / "rolling_volatility.csv")
            summary = summary_table(returns.assign(EqualWeight=portfolio))
            summary.to_csv(reports / "risk_summary.csv")
            cov, corr = covariance_correlation(returns)
            cov.to_csv(reports / "annualised_covariance.csv")
            corr.to_csv(reports / "correlation.csv")
            cache = args.root / ".cache/matplotlib"
            cache.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
            from .plots import make_figures
            make_figures(prices, returns, portfolio, reports / "figures")
            required=["data/processed/"+name for name in ["daily_returns.csv","portfolio_returns.csv",
                      "portfolio_wealth.csv","portfolio_drawdown.csv","rolling_volatility.csv"]]
            required += ["reports/"+name for name in ["risk_summary.csv","annualised_covariance.csv","correlation.csv"]]
            required += ["reports/figures/"+name for name in ["01_normalised_prices.png","02_correlation.png",
                         "03_rolling_volatility.png","04_portfolio_drawdown.png","05_portfolio_losses.png"]]
            publish_run(args.root,stage,"milestone1",required)
        print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
        print("Published verified reports and five figures. All risk measures are descriptive, not forecasts.")
    except Exception as exc:
        if args.command == "backtest":
            print(f"Milestone 5 failed: {exc}\nNo trade, date or strategy is silently replaced or skipped.",file=sys.stderr)
            sys.exit(1)
        if args.command == "allocate":
            print(f"Milestone 4 failed: {exc}\nNo matrix, optimisation or allocation is silently replaced.",file=sys.stderr)
            sys.exit(1)
        if args.command == "forecast-ml":
            print(f"Milestone 3 failed: {exc}\nNo ETF, fit or evaluation date is silently omitted.", file=sys.stderr)
            sys.exit(1)
        if args.command == "forecast":
            print(f"Milestone 2 failed: {exc}\nNo model or evaluation date is silently skipped. "
                  "Check input provenance and the reported forecast origin before rerunning.", file=sys.stderr)
            sys.exit(1)
        print(f"Milestone 1 failed: {exc}\nNo prices are filled or fabricated. "
              "For blocked downloads use: python -m portfolio_risk run --csv PATH --source "
              "'Provider, retrieval date, split/dividend-adjusted Close'", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
