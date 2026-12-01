"""US EPA Air Quality Index for PM2.5 (2024 breakpoints) and plain-language health advice."""
from __future__ import annotations

import math

import numpy as np

from .config import AQI_BREAKPOINTS, AQI_CATEGORIES

ADVICE = {
    "Good": "Air quality is satisfactory. Enjoy outdoor activities.",
    "Moderate": "Unusually sensitive people should consider reducing long outdoor exertion.",
    "Unhealthy for Sensitive Groups":
        "Children, older adults and people with asthma or heart disease should limit "
        "long outdoor exertion.",
    "Unhealthy": "Everyone should reduce outdoor exertion; sensitive groups should stay "
                 "indoors where possible. Consider an N95 mask outside.",
    "Very Unhealthy": "SMOG ALERT: avoid outdoor activity. Schools should keep children "
                      "indoors. Wear an N95 mask outside; keep windows closed.",
    "Hazardous": "SMOG EMERGENCY: everyone should stay indoors. Outdoor school and sports "
                 "activities should stop. Asthma patients keep medication ready.",
}


def _truncate(pm25: float) -> float:
    """EPA truncates 24-hour PM2.5 to one decimal place before looking up the breakpoint."""
    return math.floor(pm25 * 10) / 10


def pm25_to_aqi(pm25: float) -> int:
    """Convert a 24-hour mean PM2.5 (µg/m3) to the US AQI (0-500, capped at 500)."""
    if pm25 is None or (isinstance(pm25, float) and math.isnan(pm25)):
        raise ValueError("PM2.5 value is missing")
    if pm25 < 0:
        raise ValueError("PM2.5 cannot be negative")
    c = _truncate(pm25)
    for c_lo, c_hi, i_lo, i_hi, _ in AQI_BREAKPOINTS:
        if c <= c_hi:
            c = max(c, c_lo)
            return round((i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo) + i_lo)
    return 500                                           # beyond the scale


def category(pm25: float) -> str:
    c = _truncate(pm25)
    for _, c_hi, _, _, name in AQI_BREAKPOINTS:
        if c <= c_hi:
            return name
    return "Hazardous"


def category_index(pm25) -> np.ndarray:
    """Vectorised: 0 = Good ... 5 = Hazardous."""
    arr = np.floor(np.asarray(pm25, dtype=float) * 10) / 10
    edges = [b[1] for b in AQI_BREAKPOINTS[:-1]]
    return np.searchsorted(edges, arr, side="left")


def advice(pm25: float) -> str:
    return ADVICE[category(pm25)]


__all__ = ["pm25_to_aqi", "category", "category_index", "advice", "AQI_CATEGORIES"]
