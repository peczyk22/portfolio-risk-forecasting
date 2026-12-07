"""Chronological XGBoost selection, frozen configuration and final evaluation."""
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from .forecasting import ETFS, evaluation_blocks, load_forecasting_returns
from .forecast_evaluation import compare_models, variance_losses
from .forecast_models import positive_variance
from .ml_features import FEATURES, make_features, make_labels, eligible_training
from .ml_statistics import four_model_comparison, loss_differentials
from .numerics import checked_arithmetic, require_finite
from .publication import staged_run, publish_run, verify_run

MODEL_NAME = "XGBoost-SquaredError-v2"
TARGET_SCALE = 10000.0

BASE_PARAMS = dict(objective="reg:squarederror", n_estimators=100, learning_rate=.05,
                   min_child_weight=20, reg_lambda=10., reg_alpha=.1, subsample=1.,
                   colsample_bytree=1., tree_method="hist", device="cpu", random_state=42,
                   n_jobs=1, max_bin=256, verbosity=0, importance_type="gain")
CANDIDATES = {"depth2": dict(BASE_PARAMS, max_depth=2), "depth3": dict(BASE_PARAMS, max_depth=3)}


def fit_at_origin(features: pd.DataFrame, labels: pd.DataFrame, origin: pd.Timestamp,
                  params: dict) -> tuple[float, dict, dict, dict]:
    """Fit direct RV*10000 under ordinary squared error; undo linear units only.

    Positivity is validated, not guaranteed by the regression objective. No log,
    exponential, nonlinear link, clipping, or fallback forecast is used.
    """
    x, y, diagnostics = eligible_training(features, labels, origin)
    current = features.loc[[origin]]
    if not np.isfinite(current.to_numpy()).all():
        raise ValueError("Incomplete features at forecast origin.")
    try:
        if params.get("objective") != "reg:squarederror":
            raise ValueError("Revised model requires standard reg:squarederror.")
        with checked_arithmetic("Scaled variance training targets"):
            scaled_y = y * TARGET_SCALE
        require_finite(scaled_y, "Scaled variance training targets")
        if (scaled_y <= 0).any():
            raise ValueError("Scaled targets must be strictly positive.")
        model = XGBRegressor(**params)
        model.fit(x, scaled_y)
        predicted_scaled = float(model.predict(current)[0])
        positive_variance(predicted_scaled)
        with checked_arithmetic("Inverse variance scaling"):
            unscaled = predicted_scaled / TARGET_SCALE
        prediction = positive_variance(unscaled)
        importance = dict(zip(FEATURES, model.feature_importances_.astype(float).tolist()))
        # Full native configuration records resolved defaults as well as our choices.
        resolved = json.loads(model.get_booster().save_config())
    except Exception as exc:
        raise ValueError(f"{MODEL_NAME} fit/prediction failed at {origin}; scaled prediction={locals().get('predicted_scaled', 'unavailable')}, unscaled={locals().get('unscaled', 'unavailable')}: {exc}") from exc
    return prediction, diagnostics, importance, resolved


def ml_walk_forward(returns: pd.DataFrame, blocks: pd.DataFrame,
                    configurations: dict[str, dict], candidate: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """At each block fit one model per ETF, with an expanding purged daily sample."""
    rows, audits, importances, resolved = [], [], [], {}
    for etf, params in configurations.items():
        features, labels = make_features(returns[etf]), make_labels(returns[etf])
        for block in blocks.itertuples(index=False):
            try:
                pred, audit, gains, native = fit_at_origin(features, labels, block.forecast_date, params)
            except ValueError as exc:
                raise ValueError(f"ETF={etf}, date={block.forecast_date}, model={MODEL_NAME}: {exc}") from exc
            future = returns[etf].iloc[block.first:block.stop].to_numpy()
            target = float(np.mean(future**2))
            if len(future) != 21 or not np.isfinite(target) or target < 0:
                raise ValueError("Invalid next-21-session target.")
            rows.append(dict(period=block.period, forecast_date=block.forecast_date,
                             target_start_date=block.target_start_date, horizon_end_date=block.horizon_end_date,
                             etf=etf, model=MODEL_NAME, candidate=candidate,
                             predicted_variance=pred, realised_variance=target))
            audits.append(dict(period=block.period, forecast_date=block.forecast_date, etf=etf,
                               candidate=candidate, **audit))
            for feature, gain in gains.items():
                importances.append(dict(period=block.period, forecast_date=block.forecast_date,
                                        etf=etf, feature=feature, gain_importance=gain, candidate=candidate))
            resolved[etf] = native
    return pd.DataFrame(rows), pd.DataFrame(audits), pd.DataFrame(importances), resolved


def candidate_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Select only on chronological validation QLIKE; prohibit test rows."""
    if forecasts.empty or set(forecasts.period) != {"validation"}:
        raise ValueError("Selection requires validation forecasts only.")
    rows = []
    for (etf, candidate), group in forecasts.groupby(["etf", "candidate"], sort=True):
        rows.append(dict(etf=etf, candidate=candidate,
                         **variance_losses(group.realised_variance.to_numpy(),group.predicted_variance.to_numpy())))
    return pd.DataFrame(rows)


def choose_configurations(scores: pd.DataFrame) -> dict[str, str]:
    """Smallest validation QLIKE per ETF; stable candidate-name tie-break."""
    chosen = {}
    for etf, group in scores.groupby("etf"):
        chosen[etf] = str(group.sort_values(["qlike", "candidate"]).iloc[0].candidate)
    return chosen


def load_baselines(root: Path, returns: pd.DataFrame, provenance: dict) -> tuple[pd.DataFrame, str]:
    """Check prior-run input hashes and every saved target/date before reuse."""
    bundle, _ = verify_run(root, "milestone2")
    manifest = json.loads((bundle/"reports/volatility_experiment.json").read_text())
    for field in ("raw_prices_sha256", "returns_sha256"):
        if manifest.get(field) != provenance[field]:
            raise ValueError("Milestone 2 baseline input provenance does not match current returns.")
    content = (root/"reports/volatility_forecasts.csv").read_bytes()
    expected_digest = manifest.get("output_sha256", {}).get("reports/volatility_forecasts.csv")
    if not expected_digest or hashlib.sha256(content).hexdigest() != expected_digest:
        raise ValueError("Baseline forecast checksum mismatch. Explicitly regenerate using the forecast command.")
    base = pd.read_csv(BytesIO(content), float_precision="round_trip",
                       parse_dates=["forecast_date","target_start_date","horizon_end_date"])
    compare_models(base, returns.index)
    expected = []
    for b in evaluation_blocks(returns.index).itertuples(index=False):
        for etf in ETFS:
            expected.append(dict(period=b.period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                                 horizon_end_date=b.horizon_end_date,etf=etf,
                                 expected_target=float(np.mean(returns[etf].iloc[b.first:b.stop].to_numpy()**2))))
    keys = ["period","forecast_date","target_start_date","horizon_end_date","etf"]
    actual = base.drop_duplicates(keys)
    check = pd.DataFrame(expected).merge(actual,on=keys,how="outer",indicator=True)
    if (not check._merge.eq("both").all() or len(base)!=3*len(expected)
            or not np.allclose(check.realised_variance,check.expected_target,rtol=1e-10,atol=1e-12)):
        raise ValueError("Milestone 2 baseline dates/targets differ from verified blocks.")
    return base, hashlib.sha256(content).hexdigest()


def freeze_selection(path: Path, specification: dict) -> str:
    """Persist selection before any test fit; refuse changed selections on reruns."""
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["specification"] != specification:
            raise ValueError("Frozen ML specification differs. Preserve the existing experiment; use a new research root.")
    else:
        saved = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),specification=specification)
        with path.open("x") as stream:
            json.dump(saved,stream,indent=2)
            stream.write("\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_ml(root: Path) -> pd.DataFrame:
    """Run validation selection first, freeze, then evaluate final test once configured."""
    returns, provenance = load_forecasting_returns(root)
    # Baselines are validated but their performance never enters model selection.
    baselines, baseline_hash = load_baselines(root,returns,provenance)
    blocks = evaluation_blocks(returns.index)
    validation = blocks[blocks.period=="validation"]
    report = root/"reports"
    report.mkdir(parents=True,exist_ok=True)
    val_runs, val_audits, val_importances, native_configs = [], [], [], {}
    print("Milestone 3: fitting two preset candidates on validation only.",flush=True)
    for candidate, params in CANDIDATES.items():
        f,a,i,n = ml_walk_forward(returns,validation,{etf:params for etf in ETFS},candidate)
        val_runs.append(f); val_audits.append(a); val_importances.append(i)
        native_configs[candidate] = n
    all_validation = pd.concat(val_runs,ignore_index=True)
    scores = candidate_scores(all_validation)
    chosen = choose_configurations(scores)
    selected_params = {etf:CANDIDATES[name] for etf,name in chosen.items()}
    specification = dict(input_returns_sha256=provenance["returns_sha256"],baseline_sha256=baseline_hash,
                         candidates=CANDIDATES,chosen=chosen,selected_parameters=selected_params,
                         validation_scores=scores.to_dict("records"),selection_metric="validation QLIKE per ETF",
                         features=list(FEATURES),label="mean next 21 decimal squared returns",
                         transformation="direct RV * 10000 training; prediction / 10000, no nonlinear transform",
                         model_identifier=MODEL_NAME, target_scale=TARGET_SCALE,
                         native_validation_configs=native_configs,
                         versions={p:version(p) for p in ["xgboost","scikit-learn","numpy","pandas","scipy"]})
    decisions=report/"decisions"
    decisions.mkdir(parents=True,exist_ok=True)
    decision_path=decisions/"ml_v2_frozen_configuration.json"
    frozen_hash = freeze_selection(decision_path,specification)
    with staged_run(root,"milestone3_v2") as stage:
        report=stage/"reports"
        report.mkdir(parents=True,exist_ok=True)
        all_validation.to_csv(report/"ml_v2_validation_candidates.csv",index=False)
        scores.to_csv(report/"ml_v2_validation_selection.csv",index=False)
        print(f"Configuration frozen: {chosen}. Starting final test; no further selection.",flush=True)
        test_started = datetime.now(timezone.utc).isoformat()
        test, test_audit, test_importance, _ = ml_walk_forward(returns,blocks[blocks.period=="test"],selected_params,"frozen")
        keep = all_validation.apply(lambda row: row.candidate==chosen[row.etf],axis=1)
        selected_val = all_validation.loc[keep]
        forecasts = pd.concat([selected_val,test],ignore_index=True)
        consolidated = pd.concat([baselines,forecasts.drop(columns="candidate")],ignore_index=True)
        comparison = four_model_comparison(consolidated, returns.index)
        differentials, uncertainty = loss_differentials(consolidated, returns.index)
        val_audit = pd.concat(val_audits,ignore_index=True)
        val_importance = pd.concat(val_importances,ignore_index=True)
        # Retain all candidate audits, clearly labelled; feature chart uses selected validation fits only.
        audits = pd.concat([val_audit,test_audit],ignore_index=True)
        importance = pd.concat([val_importance[val_importance.apply(lambda row:row.candidate==chosen[row.etf],axis=1)],
                                test_importance],ignore_index=True)
        forecasts.to_csv(report/"ml_v2_forecasts.csv",index=False)
        consolidated.to_csv(report/"ml_v2_all_model_forecasts.csv",index=False)
        comparison.to_csv(report/"ml_v2_model_comparison.csv",index=False)
        cross = comparison.copy()
        garch = cross[cross.model=="GARCH11"].set_index(["period","etf"]).qlike
        cross["qlike_difference_vs_garch"] = [row.qlike-garch.loc[(row.period,row.etf)]
                                             for row in cross.itertuples(index=False)]
        cross["within_etf_qlike_rank"] = cross.groupby(["period","etf"]).qlike.rank(method="average")
        cross.groupby(["period","model"],as_index=False)[["qlike_difference_vs_garch","within_etf_qlike_rank"]].mean().to_csv(
            report/"ml_v2_cross_etf_comparison.csv",index=False)
        audits.to_csv(report/"ml_v2_training_audit.csv",index=False)
        importance.to_csv(report/"ml_v2_feature_importance.csv",index=False)
        differentials.to_csv(report/"ml_v2_qlike_differences.csv",index=False)
        uncertainty.to_csv(report/"ml_v2_qlike_uncertainty.csv",index=False)
        manifest = dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),test_started_at_utc=test_started,
                        frozen_configuration_sha256=frozen_hash,**provenance,baseline_sha256=baseline_hash,
                        selected=chosen,fit_count=len(audits),forecast_count=len(forecasts),
                        uncertainty="Bartlett HAC mean interval; primary 3 block lags; sensitivity 1 and 6",
                        prior_test_inspection="Milestone 2 final baseline scores already inspected; holdout not pristine.")
        (report/"ml_v2_experiment.json").write_text(json.dumps(manifest,indent=2)+"\n")
        from .ml_plots import ml_figures
        ml_figures(consolidated,comparison,importance,report/"figures")
        (report/"ml_v2_frozen_configuration.json").write_bytes(decision_path.read_bytes())
        required=["reports/"+name for name in ["ml_v2_validation_candidates.csv","ml_v2_validation_selection.csv",
                  "ml_v2_forecasts.csv","ml_v2_all_model_forecasts.csv","ml_v2_model_comparison.csv",
                  "ml_v2_cross_etf_comparison.csv","ml_v2_training_audit.csv","ml_v2_feature_importance.csv",
                  "ml_v2_qlike_differences.csv","ml_v2_qlike_uncertainty.csv","ml_v2_experiment.json",
                  "ml_v2_frozen_configuration.json"]]
        required += ["reports/figures/"+name for name in ["11_ml_v2_spy_volatility.png",
                     "12_ml_v2_model_performance.png","13_ml_v2_feature_importance.png"]]
        publish_run(root,stage,"milestone3_v2",required,("reports/ml_v2_experiment.json",))

    print(comparison.to_string(index=False))
    return comparison
