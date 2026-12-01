# Deliverable 2: Dataset Analysis and AI Model Design

Every number below is produced by `python -m smogcast.pipeline` and stored in `reports/metrics.json`.

## 2.1 Data audit

| File | Rows | Coverage | Issues found |
|---|---|---|---|
| `air_quality_hourly.csv` | 37,992 hours | 1 Aug 2022 – 30 Nov 2026 | 77 missing hours (mostly the first days of CAMS); **60-hour emission dropout 13–16 Dec 2022** |
| `weather_hourly.csv` | 37,992 hours | same | 48 missing hours (the last 2 days, not yet published) |
| `lahore_airport_station_hourly.csv` | 28,119 hours | Aug 2022 – Oct 2025 | Used for cross-checking only |

**Emission dropout.** From 13 Dec 2022 17:00 to 16 Dec 2022 04:00, every CAMS pollutant collapses to
clean background levels: PM2.5 below 1 µg/m³, and CO about 60 µg/m³ instead of the usual hundreds to
thousands. This happens between two days above 180 µg/m³, which is physically impossible. The rule
"PM2.5 < 3 µg/m³ **and** CO < 100 µg/m³" flags exactly these 60 hours and nothing else, and they are set to
missing.

**Weather cross-check (NASA POWER vs. Lahore Airport station, 1,171 days):**

| Variable | Correlation | Mean bias (POWER − station) |
|---|---|---|
| Temperature | 0.97 | −0.07 °C |
| Dew point | 0.96 | −3.6 °C |
| Relative humidity | 0.74 | −9.8 % |
| Wind speed | 0.59 | +1.6 m/s |

Temperature and dew point agree closely. Wind is weaker: a grid-cell average at 10 m is windier than an
airport anemometer. Wind is therefore used as a relative signal (calm vs. windy), not an absolute value.

## 2.2 Exploratory analysis

* **Strong seasonality:** the monthly mean PM2.5 is 140 µg/m³ in January, 120 in December and 106 in
  November, compared with 36 in April. October–January is the smog season.
* **Each winter is similar:** 35–42 days per season are Very Unhealthy or worse (PM2.5 ≥ 125.5), and only
  0–3 days are Hazardous. The highest daily value is 280 µg/m³ (Nov 2024).
* **Smog is persistent:** the correlation between today and tomorrow is 0.89 (0.61 at 7 days). This makes
  "tomorrow = today" a strong baseline.
* **Weather links (correlation with next-day PM2.5):** temperature −0.55, pressure +0.54, wind speed −0.32,
  night wind −0.26. Cold, calm, high-pressure days, which bring stable air and inversions, are followed by
  dirtier air.
* **Category mix:** Unhealthy 41%, USG 32%, Moderate 15%, Very Unhealthy 11%, Hazardous 0.4%. Good days
  are almost absent.

## 2.3 Preprocessing

| Step | Implementation |
|---|---|
| Schema and type checks | Required columns enforced; non-numeric values become missing |
| Range checks | PM2.5 0–1500 µg/m³; temperature −10 to 55 °C |
| Duplicates | Duplicate timestamps removed (none found) |
| Dropout cleaning | Rule above (60 hours) |
| Hourly → daily | Daily mean only if ≥ 18 of 24 hours are valid; otherwise missing |
| Wind direction | Averaged as a vector (u, v), because the average of 350° and 10° is north, not 180° |
| Time zone | All three sources aligned to Pakistan local time (UTC+5) |
| Missing days | Not imputed. A day with any missing feature is not used for training (6 PM2.5 days, 2 weather days) |

## 2.4 Feature engineering (30 features, all known by the end of the forecast day)

| Group | Features | Why |
|---|---|---|
| Pollution history (9) | today's mean, today's **evening (18–23 h) mean**, today's max, lags 1/2/6 days, 3- and 7-day means, day-to-day change | Persistence and the evening build-up |
| Other pollutants (5) | PM10, CO, NO₂, dust, aerosol optical depth | Source mix (traffic, burning, dust) |
| Weather today (13) | temperature mean/min/range, humidity, dew point, rain, pressure, wind speed, night wind, wind u/v, pressure change, temperature change | Inversions, mixing, washout |
| Calendar (3) | day-of-year sine and cosine, weekend flag | Season without a December/January jump |

Target: the mean PM2.5 of the next day. A unit test changes all future data and checks that today's
features stay identical (no leakage).

## 2.5 Candidate models

| Model | Role | Why |
|---|---|---|
| Persistence | Baseline | "Tomorrow = today" is what people already assume |
| Seasonal average | Baseline | Knows the season but not today |
| Ridge regression | Linear | Simple, fast, interpretable |
| Random forest | Non-linear trees | Robust on small tabular data |
| Gradient boosting (HistGradientBoosting) | Non-linear trees | Usually the strongest on tabular data |
| Neural network (MLP) | Deep-learning representative | Tests whether a neural net helps with about 1,000 samples |
| Ensemble (ridge + boosting) | Average | Combines a linear and a non-linear view |

## 2.6 Evaluation protocol

* **Chronological split:** train 10 Aug 2022 – 31 Jul 2025 (1,077 days, 3 smog seasons), test
  1 Aug 2025 – 28 Nov 2026 (485 days: the full 2025/26 season and the start of 2026/27). The test period is
  used once, at the end.
* **Validation:** 4-fold expanding-window `TimeSeriesSplit` inside the training period, used for tuning,
  model selection and alert calibration.
* **Tuning:** small grids per model (see `models.TUNING_GRIDS`) searched with that time-series CV.
* **Selection rule:** lowest validation MAE. A simpler model is preferred if it is within 2%
  (ridge < boosting < forest < ensemble < neural network).
* **Metrics:** MAE (main), RMSE, R², bias, skill vs. persistence, AQI category accuracy, alert recall,
  precision and false alarms, and range coverage.
* **Walk-forward:** each season from 2023/24 onward is forecast by a model trained only on earlier days.
* **Alert trigger:** the highest forecast level whose recall on out-of-fold *training* predictions reaches 85%.
* **Uncertainty:** 10th/90th-percentile gradient-boosting models, widened by a split-conformal margin
  computed on the last 365 training days.

## 2.7 Workflow

```
download.py → data.py (validate, clean, hourly→daily) → features.py (30 causal features)
   → evaluation.py: time-series CV + tuning → selection rule → alert calibration → conformal margin
   → single test-period evaluation + walk-forward + permutation importance
   → final refit on all days → models/smogcast_model.joblib → forecast.py
```
