"""Next-day smog forecast for Lahore.

    python -m smogcast.forecast                     # forecast for the day after the latest data
    python -m smogcast.forecast --date 2025-11-14   # forecast issued on that evening
    python -m smogcast.forecast --date 2025-11-14 --json

Uses only information available by the end of the chosen day. For past dates the actual
outcome is shown too, so the forecast can be checked.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from . import aqi, config, data, features as F


def load_bundle(path=config.MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m smogcast.pipeline` first")
    return joblib.load(path)


def forecast(date: str | None = None, bundle: dict | None = None,
             daily: pd.DataFrame | None = None) -> dict:
    bundle = bundle or load_bundle()
    if daily is None:
        daily, _ = data.build_daily(save=False)
    feats = F.build_features(daily)
    cols = bundle["features"]
    usable = feats.dropna(subset=cols)
    if usable.empty:
        raise ValueError("no day has complete input data")
    if date is None:
        day = usable.index.max()
    else:
        day = pd.Timestamp(date)
        if day not in feats.index:
            raise ValueError(f"{day.date()} is outside the data "
                             f"({feats.index.min().date()} to {feats.index.max().date()})")
        if day not in usable.index:
            missing = feats.loc[day, cols].isna()
            raise ValueError(f"input data incomplete for {day.date()}: "
                             f"{', '.join(missing[missing].index[:5])}")
    X = usable.loc[[day], cols]
    pm = max(0.0, float(bundle["model"].predict(X)[0]))
    margin = bundle.get("interval_margin_pm25", 0.0)        # conformal correction
    low = max(0.0, min(float(bundle["quantiles"]["low"].predict(X)[0]) - margin, pm))
    high = max(float(bundle["quantiles"]["high"].predict(X)[0]) + margin, pm)
    target = day + pd.Timedelta(days=1)
    out = {
        "issued_on": str(day.date()), "forecast_for": str(target.date()),
        "pm25_forecast": round(pm, 1), "pm25_range_80pct": [round(low, 1), round(high, 1)],
        "aqi": aqi.pm25_to_aqi(pm), "category": aqi.category(pm),
        "smog_alert": bool(pm >= bundle["alert_trigger_pm25"]),
        "advice": aqi.advice(pm), "today_pm25": round(float(X["pm25_today"].iloc[0]), 1),
        "model": bundle["model_name"],
    }
    actual = feats.loc[day, F.TARGET]
    if not np.isnan(actual):
        out["actual_pm25"] = round(float(actual), 1)
        out["actual_category"] = aqi.category(actual)
        out["error"] = round(pm - float(actual), 1)
        # The deployed model is refitted on all labelled days, so a past day it was trained on
        # is not a fair test. The honest test results are in reports/ (model fitted on 2022-25).
        out["in_training_data"] = bool(day <= pd.Timestamp(bundle["trained_through"]))
    return out


def _print(r: dict) -> None:
    bar = "=" * 62
    print(bar)
    print(f" SmogCast Lahore  -  forecast for {pd.Timestamp(r['forecast_for']):%A %d %B %Y}")
    print(bar)
    print(f" Predicted PM2.5 : {r['pm25_forecast']} µg/m³   (likely {r['pm25_range_80pct'][0]}"
          f" - {r['pm25_range_80pct'][1]})")
    print(f" US AQI          : {r['aqi']}  ->  {r['category'].upper()}")
    print(f" Smog alert      : {'YES' if r['smog_alert'] else 'no'}")
    print(f" Advice          : {r['advice']}")
    print(f" Today's PM2.5   : {r['today_pm25']} µg/m³   (issued {r['issued_on']}, {r['model']})")
    if "actual_pm25" in r:
        print(f" What happened   : {r['actual_pm25']} µg/m³, {r['actual_category']} "
              f"(error {r['error']:+})")
        if r.get("in_training_data"):
            print("   note: this day is inside the deployed model's training data, so this is")
            print("   not a fair test. Honest test results: reports/test_results.csv")
    print(bar)


def main() -> None:
    p = argparse.ArgumentParser(description="SmogCast Lahore next-day forecast")
    p.add_argument("--date", help="day the forecast is issued (YYYY-MM-DD); default: latest")
    p.add_argument("--json", action="store_true", help="print JSON only")
    a = p.parse_args()
    r = forecast(a.date)
    print(json.dumps(r, indent=2)) if a.json else _print(r)


if __name__ == "__main__":
    main()
