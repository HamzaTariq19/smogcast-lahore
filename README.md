# SmogCast Lahore

**Next-day smog forecasting and early-warning system for Lahore, Pakistan, built with machine learning.**

Every evening, SmogCast predicts tomorrow's average PM2.5 concentration. It converts that number into the
US EPA Air Quality Index (AQI), gives an 80% "likely range", and issues a **smog alert** with plain-language
health advice when tomorrow is expected to be *Very Unhealthy* or worse.

**Project report:** [AI_Project_SmogCast_53392_56963_54384_52981.pdf](docs/AI_Project_SmogCast_53392_56963_54384_52981.pdf)

```
==============================================================
 SmogCast Lahore  -  forecast for Sunday 21 December 2025
==============================================================
 Predicted PM2.5 : 141.6 µg/m³   (likely 122.8 - 158.0)
 US AQI          : 217            ->  VERY UNHEALTHY
 Smog alert      : YES
 Advice          : SMOG ALERT:    Avoid outdoor activity. Schools should keep children ...
 Today's PM2.5   : 153.8 µg/m³    (issued 2025-12-20, Random forest)
 What happened   : 139.6 µg/m³,   Very Unhealthy (error +2.0)
==============================================================
```

The forecast tool's model is refitted on all data, so past-day checks like this one are illustrations,
not tests. The honest test scores below come from a model that never saw the test period.

## Results at a glance

All results are on an **untouched test period (Aug 2025 – Nov 2026)**. The model never saw this period while
it was being trained, tuned or selected.

| | Persistence baseline ("tomorrow = today") | **SmogCast (random forest)** |
|---|---|---|
| Mean absolute error | 13.94 µg/m³ | **11.02 µg/m³ (21% better)** |
| Smog-season error (Oct–Jan) | 18.96 µg/m³ | **14.99 µg/m³ (21% better)** |
| Correct AQI category | 68.4% | **75.9%** (99.6% within one category) |
| Smog-alert days caught | 46 of 56, but needs **15 false alarms** | **46 of 56 with 8 false alarms** |
| 80% forecast range really covers | n/a | **87.6%** of days |

In **walk-forward tests**, each winter is forecast using only earlier data. In all four smog seasons since 2023,
the selected model beats the baseline by 16–29%.

![Forecast vs actual](reports/figures/06_forecast_vs_actual_test.png)

## How it works

```
 Open-Meteo / CAMS (hourly pollution) ─┐
 NASA POWER (hourly weather) ──────────┼─► clean & validate ─► daily table ─► 30 features known by tonight
 Lahore Airport station (check only) ──┘                                         │
                                                                                 ▼
          time-series CV on 2022–2025: 2 baselines + 5 ML models, tuning, selection rule
                                                                                 ▼
     random forest ─► PM2.5 tomorrow ─► AQI + category + advice ─► alert if ≥ 120.5 µg/m³ (calibrated)
                      quantile models + conformal correction ─► 80% likely range
```

* **No look-ahead:** every feature for a forecast issued on day D uses only data available by the end of day D.
  A unit test checks this.
* **Chronological evaluation:** data is never shuffled. Tuning uses expanding-window time-series
  cross-validation inside 2022–2025, and the test period is scored once.
* **Seven candidates:** persistence and seasonal-average baselines, ridge regression, random forest, gradient
  boosting, a neural network (MLP) and a ridge + boosting ensemble.
* **Alert calibration:** a missed smog day is worse than a false alarm. The alert trigger is therefore set
  (on training data only) to catch at least 85% of smog days.
* **Honest uncertainty:** the raw 10–90% quantile models covered only 65% of days. A split-conformal
  correction fixes this to 88%.

## Data

| Source | What | Period | Notes |
|---|---|---|---|
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (CAMS global) | Hourly PM2.5, PM10, CO, NO₂, SO₂, O₃, dust, aerosol optical depth | Aug 2022 – Nov 2026 (37,992 h) | Model-based estimates, not street monitors |
| [NASA POWER](https://power.larc.nasa.gov/) hourly | Temperature, humidity, dew point, rain, pressure, wind speed and direction | Same | Gap-free; MERRA-2 based |
| [Meteostat](https://meteostat.net/) station 41640 | Measured weather at Lahore Airport | Aug 2022 – Oct 2025 | Used only to cross-check NASA POWER (temperature r = 0.97) |

`data/raw/provenance.json` records every URL and the download time. `python -m smogcast.download`
re-downloads everything.

**Data-quality finding:** from 13 to 16 December 2022, CAMS reports near-zero values for every pollutant,
which is physically impossible for Lahore in winter (an emission-input dropout). These 60 hours are detected
by a rule and set to missing.

## Quick start

```bash
git clone https://github.com/HamzaTariq19/smogcast-lahore.git
cd smogcast-lahore
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m smogcast.pipeline                      # full experiment, ~2-3 min: figures, metrics, model
python -m smogcast.forecast                      # forecast from the latest data in data/raw
python -m smogcast.forecast --date 2025-12-20    # forecast issued on a past evening (with the real outcome)
pytest                                           # 34 tests
```

**In VS Code:** open the folder, then **Terminal → Run Task…** and pick a `SmogCast` task (run the full
experiment, run the tests, or make a forecast). `Ctrl+Shift+B` runs the full experiment. The tasks use
the `.venv` environment created above.

Options: `python -m smogcast.pipeline --quick` skips hyperparameter tuning (about 1 minute).
`python -m smogcast.forecast --json` gives machine-readable output.

**Google Colab:** `!git clone …`, `%cd` into the folder, `!pip install -q .`, then run the commands above with `!`.

## Project structure

```
├── data/
│   ├── raw/                     hourly CSVs from the three sources + provenance.json
│   └── processed/               lahore_daily.csv 
├── src/smogcast/
│   ├── config.py                location, sources, split dates, AQI breakpoints, alert rule
│   ├── download.py              re-download the raw data (Open-Meteo, NASA POWER, Meteostat)
│   ├── data.py                  validation, dropout cleaning, hourly → daily, weather cross-check
│   ├── aqi.py                   US EPA 2024 PM2.5 → AQI, categories, health advice
│   ├── features.py              30 leakage-free features, next-day target
│   ├── models.py                baselines, 5 ML candidates, tuning grids, quantile models
│   ├── evaluation.py            time-series CV, tuning, selection, alerts, walk-forward, conformal
│   ├── plots.py                 10 figures
│   ├── pipeline.py              end-to-end experiment
│   └── forecast.py              command-line forecaster
├── tests/                       34 pytest tests (AQI maths, cleaning, no-leakage, evaluation)
├── reports/                     metrics.json, result tables (CSV) and figures
├── models/                      trained model bundle (joblib)
└── docs/                        project report (PDF), requirements, dataset & design, technical documentation
```

## Limitations

* **Model-based pollution data:** CAMS estimates are smoother than street monitors, and its highest daily
  value here is 280 µg/m³. Ground monitors in Lahore have recorded far higher peaks, so real extremes are
  probably underestimated.
* **One city, about 1,100 training days:** too little data for deep learning (the MLP was unstable).
* **Today's weather adds little; tomorrow's weather would help.** With tomorrow's (observed) weather the
  error drops by about 6–9%. Using a live weather forecast is the main next step.

Full discussion: [`docs/technical_documentation.md`](docs/technical_documentation.md).

## Data licences and attribution

Air-quality data: Open-Meteo.com (CC BY 4.0), generated using Copernicus Atmosphere Monitoring Service
information. Weather data: NASA POWER project (NASA Langley Research Center). Station data: Meteostat
(CC BY-NC 4.0). Please check each provider's current terms before reusing the data.

## Authors

- Hamza Tariq         (sapId 53392)
- Azam Khan           (sapId 56963)
- Rashid Ul Islam     (sapId 54384)
- Sammad              (sapId 52981)

BS-AI, Riphah International University · Course instructor: Mr. Anees Tariq
