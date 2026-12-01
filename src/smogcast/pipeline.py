"""End-to-end experiment: data -> EDA -> features -> tuning -> selection -> test -> alerts ->
uncertainty -> walk-forward -> importance -> final model.

    python -m smogcast.pipeline            # full run (a few minutes)
    python -m smogcast.pipeline --quick    # skip tuning, for a fast check

Outputs: reports/figures/*.png, reports/metrics.json, reports/*.csv,
data/processed/lahore_daily.csv and models/smogcast_model.joblib.
"""
from __future__ import annotations

import argparse
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from . import aqi, config, data, evaluation as ev, features as F, models, plots

ML_ORDER = ["Ridge regression", "Gradient boosting", "Random forest",
            "Ensemble (ridge + boosting)", "Neural network (MLP)"]


def _clean(obj, nd=4):
    if isinstance(obj, dict):
        return {str(k): _clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def run(quick: bool = False) -> dict:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    R: dict = {"environment": {"python": platform.python_version(),
                               "scikit_learn": sklearn.__version__, "quick": quick}}

    # ------------------------------------------------------------------ 1. data
    print("[1/9] Loading, validating and aggregating data")
    daily, rep = data.build_daily()
    R["data"] = rep
    xc = data.weather_crosscheck()
    xc.to_csv(config.REPORTS_DIR / "weather_crosscheck.csv", index=False)
    R["weather_crosscheck"] = xc.set_index("variable").to_dict("index")

    # ------------------------------------------------------------------- 2. EDA
    print("[2/9] Exploratory analysis")
    plots.timeseries(daily)
    plots.seasonality(daily)
    plots.weather_relationships(daily)
    wx, _ = data.load_weather()
    st, _ = data.load_station()
    plots.weather_crosscheck(xc, data._valid_mean(wx["temp_c"]).to_frame("temp_c").join(
        data._valid_mean(wx["wind_speed_ms"]).rename("wind_speed_ms")),
        data._valid_mean(st["temp_c"]).to_frame("temp_c").join(
        data._valid_mean(st["wind_speed_ms"]).rename("wind_speed_ms")))
    pm = daily["pm2_5"]
    seasons = {}
    for y in range(2022, 2027):
        s = pm.loc[f"{y}-10-01":f"{y + 1}-01-31"].dropna()
        if len(s):
            seasons[f"{y}/{str(y + 1)[-2:]}"] = {
                "days": len(s), "mean": s.mean(), "max": s.max(),
                "very_unhealthy_or_worse_days": int((s >= config.ALERT_THRESHOLD_PM25).sum()),
                "hazardous_days": int((s >= 225.5).sum())}
    R["eda"] = {
        "pm25_daily": pm.describe().to_dict(),
        "monthly_mean": pm.groupby(pm.index.month).mean().to_dict(),
        "seasons": seasons,
        "autocorrelation_lag1": pm.autocorr(1), "autocorrelation_lag7": pm.autocorr(7),
        "corr_next_day": daily.drop(columns=["pm2_5_max", "pm2_5_evening"]).corrwith(
            pm.shift(-1)).dropna().sort_values().to_dict(),
        "share_days_by_category": pd.Series(
            [config.AQI_CATEGORIES[i] for i in aqi.category_index(pm.dropna())]).value_counts(normalize=True).to_dict(),
    }

    # -------------------------------------------------------------- 3. features
    print("[3/9] Building features (information available by the end of each day)")
    feats = F.build_features(daily, with_tomorrow_weather=True)
    cols = F.ALL_FEATURES
    frame = F.model_frame(feats, cols)
    train, test = frame.loc[:config.TRAIN_END], frame.loc[config.TEST_START:]
    Xtr, ytr = train[cols], train[F.TARGET]
    R["split"] = {"train": [str(train.index.min().date()), str(train.index.max().date())],
                  "test": [str(test.index.min().date()), str(test.index.max().date())],
                  "train_days": len(train), "test_days": len(test), "features": len(cols),
                  "train_alert_days": int((ytr >= config.ALERT_THRESHOLD_PM25).sum()),
                  "test_alert_days": int((test[F.TARGET] >= config.ALERT_THRESHOLD_PM25).sum())}

    # ------------------------------------------------- 4. tuning + validation CV
    print("[4/9] Tuning and time-series cross-validation on the training period")
    cands = models.candidates()
    if quick:
        tuning = pd.DataFrame()
    else:
        cands, tuning = ev.tune(cands, models.TUNING_GRIDS, Xtr, ytr)
        tuning.to_csv(config.REPORTS_DIR / "tuning.csv", index=False)
    cv_table, oof = ev.time_series_cv(cands, Xtr, ytr)
    cv_table.to_csv(config.REPORTS_DIR / "validation_cv.csv", index=False)
    chosen, reason = ev.select_model(cv_table, models.BASELINES)
    R["validation"] = {"cv": cv_table.set_index("model").to_dict("index"),
                       "tuning": tuning.set_index("model").to_dict("index") if len(tuning) else {},
                       "selected_model": chosen, "selection_reason": reason}

    # Feature-group ablation for the selected model (validation CV only).
    groups = F.FEATURE_GROUPS
    sets = {"pollution history only": groups["pollution history"],
            "+ weather today": groups["pollution history"] + groups["weather today"],
            "+ calendar": groups["pollution history"] + groups["weather today"] + groups["calendar"],
            "all features (+ other pollutants)": cols}
    abl = []
    for label, fs in sets.items():
        t, _ = ev.time_series_cv({chosen: cands[chosen]}, train[fs], ytr)
        abl.append({"feature_set": label, "n_features": len(fs), "cv_MAE": t["cv_MAE"].iloc[0]})
    abl = pd.DataFrame(abl)
    abl.to_csv(config.REPORTS_DIR / "feature_ablation.csv", index=False)
    R["feature_ablation"] = abl.set_index("feature_set").to_dict("index")

    # ------------------------------------------------------------- 5. test set
    print("[5/9] Scoring every model once on the untouched test period")
    test_table, preds = ev.holdout(cands, train, test, cols)
    test_table.to_csv(config.REPORTS_DIR / "test_results.csv", index=False)
    R["test"] = test_table.set_index("model").to_dict("index")
    p_best = preds[chosen]
    plots.model_comparison(test_table)
    plots.category_confusion(test[F.TARGET], p_best)

    # Smog-season-only scores on the test period.
    smog = test.index.month.isin(config.SMOG_MONTHS) | (test["target_date"].dt.month.isin(
        config.SMOG_MONTHS))
    R["test_smog_season"] = {
        m: ev.regression_scores(test.loc[smog, F.TARGET], preds[m][smog],
                                test.loc[smog, "pm25_today"]) for m in preds}

    # Value of a weather forecast: add tomorrow's (observed) weather = a perfect forecast.
    wcols = cols + F.FORECAST_WEATHER
    wframe = F.model_frame(feats, wcols)
    wtr, wte = wframe.loc[:config.TRAIN_END], wframe.loc[config.TEST_START:]
    wv = {}
    for m in (chosen, "Gradient boosting"):
        p_today = clone(cands[m]).fit(wtr[cols], wtr[F.TARGET]).predict(wte[cols])
        p_wx = clone(cands[m]).fit(wtr[wcols], wtr[F.TARGET]).predict(wte[wcols])
        wv[m] = {"MAE_today_only": ev.regression_scores(wte[F.TARGET], p_today)["MAE"],
                 "MAE_with_perfect_tomorrow_weather": ev.regression_scores(wte[F.TARGET], p_wx)["MAE"]}
    R["weather_forecast_value"] = wv

    # ---------------------------------------------------------------- 6. alerts
    print("[6/9] Calibrating the smog alert (missed alerts cost more than false alarms)")
    trigger = ev.calibrate_trigger(ytr, oof[chosen].to_numpy())
    y_te = test[F.TARGET].to_numpy()
    R["alerts"] = {
        "threshold_pm25": config.ALERT_THRESHOLD_PM25, "recall_target": config.ALERT_RECALL_TARGET,
        "calibrated_trigger_pm25": trigger,
        "model_at_calibrated_trigger": ev.alert_scores(y_te, p_best, trigger),
        "model_at_plain_threshold": ev.alert_scores(y_te, p_best, config.ALERT_THRESHOLD_PM25),
        "persistence": ev.alert_scores(y_te, test["pm25_today"], config.ALERT_THRESHOLD_PM25),
        "persistence_lowered_to_same_recall": None,
    }
    # Fair comparison: lower the persistence trigger until it catches as many alerts.
    curve_p = ev.alert_tradeoff(y_te, test["pm25_today"].to_numpy(), np.arange(60, 160.5, 0.5))
    target_recall = R["alerts"]["model_at_calibrated_trigger"]["recall"]
    same = curve_p[curve_p["recall"] >= target_recall]
    if len(same):
        R["alerts"]["persistence_lowered_to_same_recall"] = same.sort_values(
            "trigger_pm25", ascending=False).iloc[0].to_dict()
    curve = ev.alert_tradeoff(y_te, p_best)
    curve.to_csv(config.REPORTS_DIR / "alert_tradeoff.csv", index=False)
    plots.alert_tradeoff(curve, R["alerts"]["model_at_calibrated_trigger"],
                         R["alerts"]["persistence"])

    # ----------------------------------------------------------- 7. uncertainty
    print("[7/9] Forecast ranges (10th-90th percentile)")
    q = {k: clone(m).fit(Xtr, ytr) for k, m in models.quantile_models().items()}
    raw_low, raw_high = q["low"].predict(test[cols]), q["high"].predict(test[cols])
    margin = ev.conformal_margin(models.quantile_models(), train, cols)
    low = np.maximum(0, np.minimum(raw_low - margin, p_best))
    high = np.maximum(raw_high + margin, p_best)
    raw_cov = float(np.mean((y_te >= raw_low) & (y_te <= raw_high)))
    R["uncertainty"] = {"nominal_coverage": 0.80,
                        "raw_quantile_coverage": raw_cov,
                        "raw_mean_width": float(np.mean(raw_high - raw_low)),
                        "conformal_margin_pm25": margin,
                        "test_coverage": float(np.mean((y_te >= low) & (y_te <= high))),
                        "mean_width": float(np.mean(high - low))}
    plots.forecast_vs_actual(test, p_best, low, high, trigger, chosen)

    # ---------------------------------------------------------- 8. walk-forward
    print("[8/9] Walk-forward evaluation, season by season")
    wf_models = {m: cands[m] for m in ["Persistence (baseline)", "Ridge regression",
                                       "Gradient boosting", "Ensemble (ridge + boosting)"]}
    wf_models[chosen] = cands[chosen]
    wf = ev.walk_forward(wf_models, frame, cols)
    wf.to_csv(config.REPORTS_DIR / "walk_forward.csv", index=False)
    R["walk_forward"] = {f"{r.season} | {r.model}": {"MAE": r.MAE, "skill": r.skill_vs_persistence,
                                                     "days": r.days}
                         for r in wf.itertuples()}
    plots.walk_forward(wf, chosen)

    # ------------------------------------------------- 9. importance + final model
    print("[9/9] Feature importance and final model")
    fitted = clone(cands[chosen]).fit(Xtr, ytr)
    imp = ev.importance(fitted, test[cols], test[F.TARGET])
    imp.to_csv(config.REPORTS_DIR / "feature_importance.csv", index=False)
    R["importance_top10"] = imp.head(10).set_index("feature")["mae_increase"].to_dict()
    plots.importance(imp)

    # Deployment model: refit on ALL labelled days (train + test) now that evaluation is done.
    full = frame
    bundle = {
        "model": clone(cands[chosen]).fit(full[cols], full[F.TARGET]),
        "quantiles": {k: clone(m).fit(full[cols], full[F.TARGET])
                      for k, m in models.quantile_models().items()},
        "features": cols, "model_name": chosen, "alert_trigger_pm25": trigger,
        "interval_margin_pm25": ev.conformal_margin(models.quantile_models(), full, cols),
        "trained_through": str(full.index.max().date()),
        "test_MAE": R["test"][chosen]["MAE"], "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, config.MODEL_PATH)

    with open(config.REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(_clean(R), fh, indent=2, default=str)
    b = R["test"][chosen]
    a = R["alerts"]["model_at_calibrated_trigger"]
    print(f"\nSelected model: {chosen}\n  {reason}")
    print(f"Test MAE {b['MAE']:.2f} µg/m³ (persistence "
          f"{R['test']['Persistence (baseline)']['MAE']:.2f}), skill {b['skill_vs_persistence']:+.1%}")
    print(f"Smog alerts: caught {a['caught']}/{a['alert_days']}, false alarms {a['false_alarms']} "
          f"(trigger {trigger:.1f} µg/m³)")
    print(f"Saved model -> {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
    return R


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--quick", action="store_true", help="skip hyperparameter tuning")
    run(quick=p.parse_args().quick)


if __name__ == "__main__":
    main()
