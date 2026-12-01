"""Download the raw data from three free, key-less public sources and save it as CSV.

    python -m smogcast.download              # re-download everything (a few minutes)

Sources
-------
1. Air quality - Open-Meteo Air Quality API, CAMS global atmospheric composition model
   (hourly PM2.5, PM10, CO, NO2, SO2, O3, dust, aerosol optical depth).
2. Weather     - NASA POWER hourly point data (MERRA-2 based): temperature, humidity,
   dew point, precipitation, pressure, wind speed and direction. Gap-free.
3. Station     - Meteostat bulk hourly observations from Lahore Airport (WMO 41640): real
   measured weather, used only to cross-check NASA POWER.

A ``provenance.json`` file records every URL and the download time, so the dataset is
traceable and reproducible.
"""
from __future__ import annotations

import gzip
import io
import json
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config

UA = {"User-Agent": "smogcast-research/1.0 (university project)"}


def _get(url: str, retries: int = 3, timeout: int = 180) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # network errors, rate limits
            last = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} attempts: {url}\n{last}")


# ------------------------------------------------------------------------ parsers
def parse_air_quality(payload: dict) -> pd.DataFrame:
    """Open-Meteo air-quality JSON -> hourly DataFrame indexed by local time."""
    if payload.get("error"):
        raise RuntimeError(f"Open-Meteo error: {payload.get('reason')}")
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")[[c for c in config.AQ_VARIABLES if c in df]]


def parse_power(payloads: list[dict]) -> pd.DataFrame:
    """NASA POWER hourly JSON (one per year) -> hourly DataFrame in local standard time."""
    frames = []
    for p in payloads:
        if "properties" not in p:
            raise RuntimeError(f"NASA POWER error: {str(p)[:300]}")
        df = pd.DataFrame(p["properties"]["parameter"]).replace(-999.0, np.nan)
        df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
        frames.append(df)
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()].rename(columns=config.POWER_VARIABLES)
    df.index.name = "time"
    return df[list(config.POWER_VARIABLES.values())]


def parse_meteostat(raw_gz: bytes) -> pd.DataFrame:
    """Meteostat bulk hourly CSV (UTC, no header) -> local-time DataFrame."""
    cols = ["date", "hour", "temp_c", "dew_point_c", "rel_humidity", "precip_mm", "snow",
            "wind_dir_deg", "wind_speed_kmh", "wind_gust", "pressure_hpa", "sunshine", "condition"]
    df = pd.read_csv(io.BytesIO(gzip.decompress(raw_gz)), header=None, names=cols)
    utc = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    df.index = (utc + pd.Timedelta(hours=5)).rename("time")      # Pakistan = UTC+5
    df["wind_speed_ms"] = df["wind_speed_kmh"] / 3.6
    keep = ["temp_c", "dew_point_c", "rel_humidity", "precip_mm", "wind_dir_deg",
            "wind_speed_ms", "pressure_hpa"]
    return df.loc[config.START_DATE:config.END_DATE, keep]


# ---------------------------------------------------------------------- downloads
def air_quality_url() -> str:
    return ("https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={config.LATITUDE}&longitude={config.LONGITUDE}"
            f"&hourly={','.join(config.AQ_VARIABLES)}"
            f"&start_date={config.START_DATE}&end_date={config.END_DATE}"
            "&timezone=Asia%2FKarachi")


def power_urls() -> list[str]:
    start, end = pd.Timestamp(config.START_DATE), pd.Timestamp(config.END_DATE)
    urls = []
    for year in range(start.year, end.year + 1):        # POWER hourly: one year per request
        s = max(start, pd.Timestamp(f"{year}-01-01")).strftime("%Y%m%d")
        e = min(end, pd.Timestamp(f"{year}-12-31")).strftime("%Y%m%d")
        urls.append("https://power.larc.nasa.gov/api/temporal/hourly/point"
                    f"?parameters={','.join(config.POWER_VARIABLES)}&community=RE"
                    f"&longitude={config.LONGITUDE}&latitude={config.LATITUDE}"
                    f"&start={s}&end={e}&format=JSON&time-standard=LST")
    return urls


def station_url() -> str:
    return f"https://bulk.meteostat.net/v2/hourly/{config.STATION_ID}.csv.gz"


def download_all() -> dict:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    prov = {"downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "location": {"city": config.CITY, "lat": config.LATITUDE, "lon": config.LONGITUDE},
            "period": [config.START_DATE, config.END_DATE], "sources": {}}

    print("Downloading air quality (Open-Meteo / CAMS) ...")
    url = air_quality_url()
    aq = parse_air_quality(json.loads(_get(url)))
    aq.to_csv(config.AIR_QUALITY_CSV, float_format="%.2f")
    prov["sources"]["air_quality"] = {"file": config.AIR_QUALITY_CSV.name, "url": url,
                                      "provider": "Open-Meteo Air Quality API (CAMS global)",
                                      "rows": len(aq)}

    print("Downloading weather (NASA POWER) ...")
    urls = power_urls()
    wx = parse_power([json.loads(_get(u)) for u in urls])
    wx.to_csv(config.WEATHER_CSV, float_format="%.2f")
    prov["sources"]["weather"] = {"file": config.WEATHER_CSV.name, "urls": urls,
                                  "provider": "NASA POWER hourly (MERRA-2)", "rows": len(wx)}

    print("Downloading Lahore Airport station observations (Meteostat) ...")
    url = station_url()
    st = parse_meteostat(_get(url))
    st.to_csv(config.STATION_CSV, float_format="%.2f")
    prov["sources"]["station"] = {"file": config.STATION_CSV.name, "url": url,
                                  "provider": "Meteostat bulk hourly, WMO 41640 Lahore Airport",
                                  "rows": len(st)}

    with open(config.PROVENANCE_JSON, "w") as fh:
        json.dump(prov, fh, indent=2)
    print(f"Saved raw data to {config.RAW_DIR}")
    return prov


if __name__ == "__main__":
    download_all()
