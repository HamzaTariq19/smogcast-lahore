"""AQI conversion against the official US EPA 2024 PM2.5 breakpoints."""
import math

import numpy as np
import pytest

from smogcast import aqi


@pytest.mark.parametrize("pm, expected_aqi, cat", [
    (0.0, 0, "Good"), (9.0, 50, "Good"), (9.1, 51, "Moderate"), (35.4, 100, "Moderate"),
    (35.5, 101, "Unhealthy for Sensitive Groups"), (55.5, 151, "Unhealthy"),
    (125.4, 200, "Unhealthy"), (125.5, 201, "Very Unhealthy"), (225.4, 300, "Very Unhealthy"),
    (225.5, 301, "Hazardous"), (325.4, 500, "Hazardous"),
])
def test_breakpoints(pm, expected_aqi, cat):
    assert aqi.pm25_to_aqi(pm) == expected_aqi
    assert aqi.category(pm) == cat


def test_truncation_to_one_decimal():
    # EPA truncates: 9.09 -> 9.0 -> Good, not Moderate.
    assert aqi.category(9.09) == "Good"


def test_above_scale_caps_at_500():
    assert aqi.pm25_to_aqi(900) == 500 and aqi.category(900) == "Hazardous"


def test_invalid_inputs():
    with pytest.raises(ValueError):
        aqi.pm25_to_aqi(-1)
    with pytest.raises(ValueError):
        aqi.pm25_to_aqi(math.nan)


def test_vectorised_index_matches_scalar():
    vals = np.array([3, 20, 40, 100, 150, 300])
    assert list(aqi.category_index(vals)) == [0, 1, 2, 3, 4, 5]
    for v, i in zip(vals, aqi.category_index(vals)):
        assert aqi.AQI_CATEGORIES[i] == aqi.category(v)


def test_every_category_has_advice():
    for c in aqi.AQI_CATEGORIES:
        assert aqi.ADVICE[c]
