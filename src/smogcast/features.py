"""Feature engineering for next-day forecasting.

Rule: every feature for the forecast made on day D uses only information available by the
end of day D. The target is the mean PM2.5 of day D+1. Nothing from D+1 or later leaks in.
(The only exception is the optional, clearly labelled "perfect weather forecast" experiment,
which adds day D+1 weather to measure how much a real weather forecast could help.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "target_pm25_next_day"

WEATHER_COLS = ["temp_c", "temp_min_c", "temp_range_c", "rel_humidity", "dew_point_c",
                "precip_mm", "pressure_kpa", "wind_speed_ms", "night_wind_ms", "wind_u", "wind_v"]

FEATURE_GROUPS = {
    "pollution history": ["pm25_today", "pm25_evening", "pm25_max_today", "pm25_lag1",
                          "pm25_lag2", "pm25_lag6", "pm25_mean3", "pm25_mean7", "pm25_trend"],
    "other pollutants": ["pm10", "carbon_monoxide", "nitrogen_dioxide", "dust",
                         "aerosol_optical_depth"],
    "weather today": WEATHER_COLS + ["pressure_change", "temp_change"],
    "calendar": ["doy_sin", "doy_cos", "is_weekend"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
FORECAST_WEATHER = [f"tomorrow_{c}" for c in ("temp_c", "temp_min_c", "rel_humidity",
                                              "precip_mm", "pressure_kpa", "wind_speed_ms",
                                              "night_wind_ms")]


def build_features(daily: pd.DataFrame, with_tomorrow_weather: bool = False) -> pd.DataFrame:
    """Return one row per forecast day D with all features and the D+1 target."""
    d = daily.copy()
    f = pd.DataFrame(index=d.index)
    pm = d["pm2_5"]
    f["pm25_today"] = pm
    f["pm25_evening"] = d["pm2_5_evening"]
    f["pm25_max_today"] = d["pm2_5_max"]
    f["pm25_lag1"] = pm.shift(1)
    f["pm25_lag2"] = pm.shift(2)
    f["pm25_lag6"] = pm.shift(6)
    f["pm25_mean3"] = pm.rolling(3, min_periods=3).mean()
    f["pm25_mean7"] = pm.rolling(7, min_periods=5).mean()
    f["pm25_trend"] = pm - pm.shift(1)
    for c in FEATURE_GROUPS["other pollutants"]:
        f[c] = d[c]
    for c in WEATHER_COLS:
        f[c] = d[c]
    f["pressure_change"] = d["pressure_kpa"] - d["pressure_kpa"].shift(1)
    f["temp_change"] = d["temp_c"] - d["temp_c"].shift(1)
    # Day-of-year as a point on a circle, so 31 December sits next to 1 January.
    doy = d.index.day_of_year
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["is_weekend"] = (d.index.day_of_week >= 5).astype(int)   # Sat/Sun

    if with_tomorrow_weather:
        for c in FORECAST_WEATHER:
            f[c] = d[c.removeprefix("tomorrow_")].shift(-1)

    # Target: tomorrow's mean PM2.5, and the date it refers to.
    f[TARGET] = pm.shift(-1)
    f["target_date"] = f.index + pd.Timedelta(days=1)
    return f


def model_frame(feats: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Rows usable for training/evaluation: all chosen features and the target present."""
    return feats.dropna(subset=columns + [TARGET])
