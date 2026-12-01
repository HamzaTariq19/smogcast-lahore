"""Load, validate and aggregate the raw hourly data into one clean daily table.

Each loader returns ``(dataframe, report)``; the report records what was removed and why,
so preprocessing is auditable. Hours are local Pakistan time (UTC+5) in all three files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing column(s) {missing}")


def _load_hourly(path, name: str, required: list[str]) -> tuple[pd.DataFrame, dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m smogcast.download`")
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    _require(df, required, name)
    df = df.apply(pd.to_numeric, errors="coerce")
    n_dupes = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated()].sort_index()
    return df, {"file": path.name, "hours": len(df), "duplicate_hours_removed": n_dupes,
                "first": str(df.index.min()), "last": str(df.index.max())}


def load_air_quality(path=config.AIR_QUALITY_CSV) -> tuple[pd.DataFrame, dict]:
    df, rep = _load_hourly(path, "air quality", ["pm2_5"])
    lo, hi = config.PM25_VALID_RANGE
    bad = ~df["pm2_5"].between(lo, hi) & df["pm2_5"].notna()
    df.loc[bad, "pm2_5"] = np.nan
    dropout = pd.Series(False, index=df.index)
    if "carbon_monoxide" in df:
        dropout = (df["pm2_5"] < config.DROPOUT_PM25_MAX) & \
                  (df["carbon_monoxide"] < config.DROPOUT_CO_MAX)
        df.loc[dropout, :] = np.nan
    rep.update(pm25_out_of_range_set_missing=int(bad.sum()),
               emission_dropout_hours_set_missing=int(dropout.sum()),
               emission_dropout_period=[str(df.index[dropout].min()), str(df.index[dropout].max())]
               if dropout.any() else None,
               pm25_missing_hours=int(df["pm2_5"].isna().sum()))
    return df, rep


def load_weather(path=config.WEATHER_CSV) -> tuple[pd.DataFrame, dict]:
    df, rep = _load_hourly(path, "weather", list(config.POWER_VARIABLES.values()))
    lo, hi = config.TEMP_VALID_RANGE
    bad = ~df["temp_c"].between(lo, hi) & df["temp_c"].notna()
    df.loc[bad, "temp_c"] = np.nan
    rep.update(temp_out_of_range_set_missing=int(bad.sum()),
               missing_hours=int(df["temp_c"].isna().sum()))
    return df, rep


def load_station(path=config.STATION_CSV) -> tuple[pd.DataFrame, dict]:
    return _load_hourly(path, "station", ["temp_c", "rel_humidity", "wind_speed_ms"])


# ------------------------------------------------------------------ daily aggregation
def _valid_mean(s: pd.Series) -> pd.Series:
    """Daily mean, but only for days with at least MIN_HOURS_PER_DAY valid hours."""
    g = s.resample("D")
    return g.mean().where(g.count() >= config.MIN_HOURS_PER_DAY)


def daily_air_quality(aq: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({c: _valid_mean(aq[c]) for c in aq.columns})
    out["pm2_5_max"] = aq["pm2_5"].resample("D").max().where(out["pm2_5"].notna())
    evening = aq["pm2_5"][aq.index.hour >= 18]           # 18:00-23:00: the evening build-up
    out["pm2_5_evening"] = evening.resample("D").mean().reindex(out.index)
    return out


def daily_weather(wx: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "temp_c": _valid_mean(wx["temp_c"]),
        "temp_min_c": wx["temp_c"].resample("D").min(),
        "temp_max_c": wx["temp_c"].resample("D").max(),
        "rel_humidity": _valid_mean(wx["rel_humidity"]),
        "dew_point_c": _valid_mean(wx["dew_point_c"]),
        "precip_mm": wx["precip_mm"].resample("D").sum(min_count=config.MIN_HOURS_PER_DAY),
        "pressure_kpa": _valid_mean(wx["pressure_kpa"]),
        "wind_speed_ms": _valid_mean(wx["wind_speed_ms"]),
    })
    night = wx["wind_speed_ms"][wx.index.hour <= 6]        # calm nights trap smoke
    out["night_wind_ms"] = night.resample("D").mean().reindex(out.index)
    # Wind direction must be averaged as a vector, not as degrees (350° and 10° are close).
    rad = np.deg2rad(wx["wind_dir_deg"])
    u = (wx["wind_speed_ms"] * np.sin(rad)).resample("D").mean()
    v = (wx["wind_speed_ms"] * np.cos(rad)).resample("D").mean()
    out["wind_u"], out["wind_v"] = u, v
    out["temp_range_c"] = out["temp_max_c"] - out["temp_min_c"]   # large range ~ inversions
    for c in ("temp_min_c", "temp_max_c", "night_wind_ms", "wind_u", "wind_v", "temp_range_c"):
        out[c] = out[c].where(out["temp_c"].notna())
    return out


def build_daily(save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Merge daily air quality and weather into one table (one row per local calendar day)."""
    aq, aq_rep = load_air_quality()
    wx, wx_rep = load_weather()
    daily = daily_air_quality(aq).join(daily_weather(wx), how="outer")
    daily = daily.loc[config.START_DATE:config.END_DATE]
    daily.index.name = "date"
    report = {"air_quality": aq_rep, "weather": wx_rep, "days": len(daily),
              "days_missing_pm25": int(daily["pm2_5"].isna().sum()),
              "days_missing_weather": int(daily["temp_c"].isna().sum())}
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        daily.to_csv(config.DAILY_CSV, float_format="%.3f")
    return daily, report


def weather_crosscheck() -> pd.DataFrame:
    """Compare NASA POWER (gridded) against the Lahore Airport station (measured), daily.

    Returns one row per variable: correlation, mean bias (POWER - station) and MAE.
    """
    wx, _ = load_weather()
    st, _ = load_station()
    rows = []
    for col, label in [("temp_c", "Temperature (°C)"), ("rel_humidity", "Relative humidity (%)"),
                       ("dew_point_c", "Dew point (°C)"), ("wind_speed_ms", "Wind speed (m/s)")]:
        a = _valid_mean(wx[col])
        b = _valid_mean(st[col])
        j = pd.concat([a, b], axis=1, keys=["power", "station"]).dropna()
        rows.append({"variable": label, "days": len(j),
                     "correlation": j["power"].corr(j["station"]),
                     "bias_power_minus_station": (j["power"] - j["station"]).mean(),
                     "mae": (j["power"] - j["station"]).abs().mean()})
    return pd.DataFrame(rows)
