"""Central configuration: location, data sources, paths, evaluation splits and AQI rules.

Every number that is a *choice* (not something learned from data) lives here so it can be
reviewed in one place and cited in the report.
"""
from __future__ import annotations

import os
from pathlib import Path


# ----------------------------------------------------------------------------- paths
def _find_project_root() -> Path:
    """Folder that holds ``data/raw``: $SMOGCAST_ROOT, else the working directory or one of its
    parents, else the source checkout. Works for editable installs, ``pip install .`` and
    running from a clone with ``PYTHONPATH=src``."""
    env = os.environ.get("SMOGCAST_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for folder in (cwd, *cwd.parents):
        if (folder / "data" / "raw").is_dir() and (folder / "pyproject.toml").is_file():
            return folder
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = _find_project_root()
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

AIR_QUALITY_CSV = RAW_DIR / "air_quality_hourly.csv"      # Open-Meteo / CAMS
WEATHER_CSV = RAW_DIR / "weather_hourly.csv"              # NASA POWER
STATION_CSV = RAW_DIR / "lahore_airport_station_hourly.csv"  # Meteostat, WMO 41640
PROVENANCE_JSON = RAW_DIR / "provenance.json"
DAILY_CSV = PROCESSED_DIR / "lahore_daily.csv"

MODEL_PATH = MODELS_DIR / "smogcast_model.joblib"

# -------------------------------------------------------------------------- location
CITY = "Lahore, Pakistan"
LATITUDE, LONGITUDE = 31.5497, 74.3436        # central Lahore
TIMEZONE = "Asia/Karachi"                     # UTC+5, no daylight saving
STATION_ID = "41640"                          # Lahore Airport (WMO id used by Meteostat)

START_DATE, END_DATE = "2022-08-01", "2026-11-30"   # CAMS global history starts Aug 2022

# Variables requested from each source.
AQ_VARIABLES = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide",
                "ozone", "dust", "aerosol_optical_depth"]
POWER_VARIABLES = {               # NASA POWER code -> our column name
    "T2M": "temp_c", "RH2M": "rel_humidity", "T2MDEW": "dew_point_c",
    "PRECTOTCORR": "precip_mm", "PS": "pressure_kpa", "WS10M": "wind_speed_ms",
    "WD10M": "wind_dir_deg",
}

# -------------------------------------------------------------------- data cleaning
MIN_HOURS_PER_DAY = 18           # a daily mean needs at least 18 of 24 valid hours
PM25_VALID_RANGE = (0.0, 1500.0)  # µg/m3; outside this is a data error
# CAMS "emission dropout": every pollutant collapses to clean background levels for a few
# days (seen 13-16 Dec 2022). Near-zero PM2.5 together with background-level CO is physically
# impossible in Lahore, so such hours are treated as missing for all pollutants.
DROPOUT_PM25_MAX = 3.0            # µg/m3
DROPOUT_CO_MAX = 100.0            # µg/m3 (Lahore CO is normally several hundred or more)
TEMP_VALID_RANGE = (-10.0, 55.0)  # °C, Lahore

# --------------------------------------------------------------------- evaluation
RANDOM_STATE = 42
# Chronological split - never shuffle time series.
TRAIN_END = "2025-07-31"   # train: Aug 2022 - Jul 2025 (three smog seasons)
TEST_START = "2025-08-01"  # test: Aug 2025 - Nov 2026 (2025/26 season + start of 2026/27)
VALIDATION_SPLITS = 4      # expanding-window TimeSeriesSplit inside the training period
# Smog season used for season-level reporting (inclusive months).
SMOG_MONTHS = (10, 11, 12, 1)

# ------------------------------------------------------------------- AQI (US EPA)
# PM2.5 24-hour breakpoints, US EPA AQI as revised in 2024 (40 CFR Part 58, Appendix G).
# (low concentration, high concentration, low AQI, high AQI, category)
AQI_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good"),
    (9.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 125.4, 151, 200, "Unhealthy"),
    (125.5, 225.4, 201, 300, "Very Unhealthy"),
    (225.5, 325.4, 301, 500, "Hazardous"),
]
AQI_CATEGORIES = [b[4] for b in AQI_BREAKPOINTS]

# Public alert: tomorrow forecast to be Very Unhealthy or worse (PM2.5 >= 125.5 µg/m3).
ALERT_THRESHOLD_PM25 = 125.5
# Missing a dangerous day is worse than a false alarm: the alert trigger is tuned on the
# training period so that at least this share of alert days is caught (recall target).
ALERT_RECALL_TARGET = 0.85
