"""No-leakage feature construction, baselines, evaluation helpers and the forecast tool."""
import numpy as np
import pandas as pd
import pytest

from smogcast import config, data, evaluation as ev, features as F, models


@pytest.fixture(scope="module")
def daily():
    return data.build_daily(save=False)[0]


@pytest.fixture(scope="module")
def feats(daily):
    return F.build_features(daily)


def test_target_is_next_day(daily, feats):
    d = pd.Timestamp("2024-11-10")
    assert feats.loc[d, F.TARGET] == pytest.approx(daily.loc[d + pd.Timedelta(days=1), "pm2_5"])
    assert feats.loc[d, "target_date"] == d + pd.Timedelta(days=1)


def test_features_use_no_future_information(daily):
    """Changing tomorrow's data must not change today's features."""
    base = F.build_features(daily)
    changed = daily.copy()
    d = pd.Timestamp("2024-11-10")
    future = changed.index > d
    changed.loc[future] = changed.loc[future] * 3 + 7
    after = F.build_features(changed)
    pd.testing.assert_series_equal(base.loc[d, F.ALL_FEATURES], after.loc[d, F.ALL_FEATURES])


def test_persistence_baseline(feats):
    fr = F.model_frame(feats, F.ALL_FEATURES).iloc[:50]
    p = models.Persistence().fit(fr, fr[F.TARGET]).predict(fr)
    assert np.allclose(p, fr["pm25_today"])


def test_seasonal_baseline_is_higher_in_winter(feats):
    fr = F.model_frame(feats, F.ALL_FEATURES)
    m = models.SeasonalClimatology().fit(fr, fr[F.TARGET])
    assert m.table_[15] > 2 * m.table_[120]          # mid-January vs end of April


def test_split_is_chronological(feats):
    fr = F.model_frame(feats, F.ALL_FEATURES)
    tr, te = fr.loc[:config.TRAIN_END], fr.loc[config.TEST_START:]
    assert tr.index.max() < te.index.min()
    assert len(set(tr.index) & set(te.index)) == 0


def test_timeseries_cv_never_trains_on_future(feats):
    X = F.model_frame(feats, F.ALL_FEATURES)
    for tr, va in ev.tscv().split(X):
        assert X.index[tr].max() < X.index[va].min()


def test_alert_scores_counts():
    y = np.array([100, 130, 140, 90, 200])
    p = np.array([126, 110, 150, 80, 210])
    s = ev.alert_scores(y, p, trigger=125.5)
    assert (s["caught"], s["missed"], s["false_alarms"]) == (2, 1, 1)


def test_calibrated_trigger_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.uniform(50, 200, 500)
    p = y + rng.normal(0, 15, 500)
    t = ev.calibrate_trigger(y, p, target_recall=0.9)
    assert t <= 125.5
    assert ev.alert_scores(y, p, t)["recall"] >= 0.9


def test_forecast_for_a_past_day():
    pytest.importorskip("joblib")
    from smogcast import forecast
    if not config.MODEL_PATH.exists():
        pytest.skip("run the pipeline first to create the model")
    r = forecast.forecast("2025-11-14")
    assert r["forecast_for"] == "2025-11-15"
    assert r["pm25_range_80pct"][0] <= r["pm25_forecast"] <= r["pm25_range_80pct"][1]
    assert "actual_pm25" in r and r["category"] in config.AQI_CATEGORIES


def test_forecast_rejects_date_outside_data():
    from smogcast import forecast
    if not config.MODEL_PATH.exists():
        pytest.skip("run the pipeline first to create the model")
    with pytest.raises(ValueError):
        forecast.forecast("2019-01-01")
