"""Loading, validation and daily aggregation."""
import numpy as np
import pandas as pd
import pytest

from smogcast import config, data


def test_raw_files_exist_and_cover_period():
    aq, rep = data.load_air_quality()
    assert rep["first"].startswith(config.START_DATE)
    assert rep["last"].startswith(config.END_DATE)
    assert aq["pm2_5"].isna().mean() < 0.01


def test_out_of_range_pm25_is_set_missing(tmp_path):
    p = tmp_path / "aq.csv"
    p.write_text("time,pm2_5\n2024-01-01 00:00,50\n2024-01-01 01:00,-5\n2024-01-01 02:00,99999\n")
    df, rep = data.load_air_quality(p)
    assert rep["pm25_out_of_range_set_missing"] == 2
    assert df["pm2_5"].notna().sum() == 1


def test_missing_column_raises(tmp_path):
    p = tmp_path / "aq.csv"
    p.write_text("time,pm10\n2024-01-01 00:00,50\n")
    with pytest.raises(ValueError, match="pm2_5"):
        data.load_air_quality(p)


def test_daily_mean_needs_enough_hours():
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    s = pd.Series(np.r_[np.full(24, 100.0), np.full(10, 50.0), np.full(14, np.nan)], index=idx)
    out = data._valid_mean(s)
    assert out.iloc[0] == 100.0 and np.isnan(out.iloc[1])     # day 2 has only 10 hours


def test_wind_direction_is_vector_averaged():
    idx = pd.date_range("2024-01-01", periods=24, freq="h")
    wx = pd.DataFrame({"temp_c": 20.0, "rel_humidity": 50.0, "dew_point_c": 10.0,
                       "precip_mm": 0.0, "pressure_kpa": 99.0, "wind_speed_ms": 2.0,
                       "wind_dir_deg": np.r_[np.full(12, 350.0), np.full(12, 10.0)]}, index=idx)
    d = data.daily_weather(wx)
    # 350° and 10° average to (nearly) north: v positive, u near zero.
    assert d["wind_v"].iloc[0] > 1.9 and abs(d["wind_u"].iloc[0]) < 0.01


def test_build_daily_shape():
    daily, rep = data.build_daily(save=False)
    assert rep["days"] == len(daily) > 1500
    assert daily.index.is_monotonic_increasing


def test_emission_dropout_hours_are_removed(tmp_path):
    p = tmp_path / "aq.csv"
    p.write_text("time,pm2_5,carbon_monoxide\n2024-01-01 00:00,150,900\n"
                 "2024-01-01 01:00,0.8,60\n2024-01-01 02:00,2.0,700\n")
    df, rep = data.load_air_quality(p)
    assert rep["emission_dropout_hours_set_missing"] == 1
    assert np.isnan(df.loc["2024-01-01 01:00", "carbon_monoxide"])
    assert df.loc["2024-01-01 02:00", "pm2_5"] == 2.0     # low PM alone is not a dropout


def test_known_dec_2022_dropout_is_cleaned():
    daily, rep = data.build_daily(save=False)
    assert rep["air_quality"]["emission_dropout_hours_set_missing"] == 60
    assert daily.loc["2022-12-14":"2022-12-15", "pm2_5"].isna().all()
