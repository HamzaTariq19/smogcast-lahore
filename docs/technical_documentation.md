# Deliverable 3: Implementation, Evaluation and Technical Documentation

## 3.1 Implementation

| Module | Responsibility |
|---|---|
| `config.py` | Location, sources, split dates, AQI breakpoints, alert rule: every choice in one place |
| `download.py` | Downloads and parses Open-Meteo, NASA POWER and Meteostat; writes `provenance.json` |
| `data.py` | Validation, dropout cleaning, hourly → daily aggregation, weather cross-check |
| `aqi.py` | US EPA 2024 PM2.5 → AQI (with EPA truncation), categories, advice |
| `features.py` | 30 leakage-free features and the next-day target |
| `models.py` | Two baselines, five ML candidates, tuning grids, quantile models |
| `evaluation.py` | Time-series CV, tuning, selection, alert metrics and calibration, walk-forward, conformal margin, permutation importance |
| `plots.py` | Ten figures |
| `pipeline.py` | End-to-end experiment |
| `forecast.py` | Command-line forecaster |

Engineering practices:
* `src/` layout, installable with `pyproject.toml`.
* Fixed seed (42).
* 34 pytest tests, including an explicit no-look-ahead test and the official AQI breakpoints.
* Every result is written to `reports/metrics.json` and CSV tables.
* The deployed model bundle stores its feature list, alert trigger, conformal margin, training end date
  and scikit-learn version.

## 3.2 Results

### Validation (time-series CV on 2022–2025) and tuning

| Model | Validation MAE (µg/m³) | Tuned setting |
|---|---|---|
| Persistence | 12.22 ± 2.81 | n/a |
| Seasonal average | 21.17 ± 3.28 | n/a |
| Ridge regression | 11.88 ± 0.58 | α = 100 (default 10: 12.23) |
| **Random forest** | **10.68 ± 1.33** | min leaf 10, 50% of features (default 10.78) |
| Gradient boosting | 11.22 ± 0.84 | learning rate 0.03, 7 leaves (default 11.79) |
| Neural network (MLP) | 16.93 ± 6.68 | (64, 32), α = 0.001 |
| Ensemble (ridge + boosting) | 10.95 ± 0.85 | tuned members |

The selection rule picks the **random forest**: it has the best validation MAE, and no simpler model is
within 2%.

### Test period (Aug 2025 – Nov 2026, scored once)

| Model | MAE | RMSE | R² | Skill vs. persistence | AQI category correct |
|---|---|---|---|---|---|
| Persistence | 13.94 | 19.92 | 0.773 | n/a | 68.4% |
| Seasonal average | 19.86 | 26.78 | 0.590 | −42% | 49.3% |
| Ridge regression | 11.72 | 22.00 | 0.723 | +16% | 77.1% |
| **Random forest** | **11.02** | **15.52** | **0.862** | **+21%** | 75.9% |
| Gradient boosting | 11.08 | 15.86 | 0.856 | +21% | 76.1% |
| Neural network (MLP) | 14.80 | 58.90 | −0.98 | −6% | 71.1% |
| Ensemble | 11.20 | 17.52 | 0.825 | +20% | 77.1% |

In the smog season alone (Oct–Jan), the error is 18.96 for persistence against 14.99 for the random forest
(+21%). The ensemble does best here (14.60, +23%). The random forest is 99.6% within one AQI category.

The **neural network** produced a few extreme wrong forecasts (RMSE 58.9 against an MAE of 14.8). With about
1,000 training days, a neural net extrapolates badly on unusual inputs. This is evidence that deep learning
is the wrong tool at this data size.

### Walk-forward: each season forecast only from earlier data

| Season | Persistence | Random forest | Skill |
|---|---|---|---|
| 2023/24 | 15.03 | 11.94 | +21% |
| 2024/25 | 23.21 | 18.58 | +20% |
| 2025/26 | 18.43 | 15.50 | +16% |
| 2026/27 (Oct–Nov) | 20.06 | 14.34 | +29% |

The forest beats persistence in every season. The ensemble is the most consistent model (+18% to +29%).

### Smog alerts (tomorrow ≥ 125.5 µg/m³; 56 such days in the test period)

| Rule | Alerts issued | Caught | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|---|
| **SmogCast, calibrated trigger 120.5** | 54 | **46** | 10 | **8** | 0.82 | 0.85 |
| SmogCast, plain trigger 125.5 | 46 | 43 | 13 | 3 | 0.77 | 0.93 |
| Persistence, trigger 125.5 | 55 | 43 | 13 | 12 | 0.77 | 0.78 |
| Persistence, lowered to catch 46 | 61 | 46 | 10 | 15 | 0.82 | 0.75 |

To catch the same 46 dangerous days, SmogCast needs **8 false alarms where persistence needs 15**.
Lowering the trigger from 125.5 to 120.5 trades 5 more false alarms for 3 fewer missed days. This is the
intended direction, because a missed smog day exposes people while a false alarm only costs a precaution.

### Forecast range

The raw 10th–90th-percentile models covered only 65% of test days, which is overconfident. After the
split-conformal correction (+7.8 µg/m³ on each side), the range covers **87.6%** of test days (target 80%),
with a mean width of 42.6 µg/m³.

### What the model relies on (permutation importance, test period)

1. **Evening PM2.5 (18–23 h): by far the strongest.** The pollution that builds up after sunset, under the
   night-time inversion, is what carries into the next day.
2. Today's mean and maximum PM2.5.
3. 3- and 7-day means, then wind direction, CO, aerosol optical depth and pressure, with small effects.

### Feature-group ablation (validation CV) and the value of a weather forecast

| Features | Validation MAE |
|---|---|
| Pollution history only (9) | 10.55 |
| + weather today (22) | 10.77 |
| + calendar (25) | 10.72 |
| All 30 | 10.68 |

The differences (≤ 0.22 µg/m³) are about 6× smaller than the fold-to-fold spread (± 1.3), so **today's
weather adds little once tonight's pollution is known**. The air already "contains" today's weather. All 30
features are kept so the model can respond to unusual weather; this is a judgment call, documented here.

What does help is **tomorrow's** weather. Adding the next day's observed weather, as a stand-in for a perfect
weather forecast, lowers the test MAE from 11.02 to 10.37 for the forest (−6%) and from 11.10 to 10.09 for
boosting (−9%). This is an upper bound, because real forecasts have errors. Using a live weather forecast is
the most valuable next step.

## 3.3 Limitations

1. **Model-based pollution data.** CAMS is a global model (~40 km grid). Its highest daily value here is
   280 µg/m³, while street monitors in Lahore record far higher peaks. The system forecasts CAMS-scale PM2.5,
   so real extremes are probably underestimated. Validating against ground monitors (US Consulate, PAQI) is
   the priority.
2. **Small data.** About 1,100 training days and 3 training seasons. Rare Hazardous days (2 in the test
   period) were both forecast as Very Unhealthy.
3. **Weather resolution.** NASA POWER wind correlates only 0.59 with the airport station.
4. **No source or event information.** Crop-burning fire counts, traffic restrictions, festivals and
   lockdowns are not modelled.
5. **One location.** One grid point represents the whole city, although pollution varies by neighbourhood.
6. **Feature choice.** All features were kept although pollution history alone was as good in validation.

## 3.4 Ethical considerations

* **Public-health stakes:** a missed alert can harm children, the elderly and people with asthma. The alert
  is calibrated to favour recall, the false-alarm cost is shown openly, and the forecast always comes with
  a likely range.
* **Over-trust:** a forecast is not a measurement. Official decisions (school closures) should combine it
  with live monitors and expert judgement. The tool prints its range and admits when a past-day check is
  not a fair test.
* **Equity:** pollution and its health effects fall hardest on outdoor workers and low-income
  neighbourhoods near kilns and industry. A city-average forecast can hide local hotspots. Alerts should
  reach people without smartphones (SMS, mosque announcements, radio) and be available in Urdu.
* **Transparency and accountability:** all data is public, every number is reproducible, and the model's
  drivers are reported. An authority using it must stay responsible for decisions.
* **Data licensing:** the CAMS/Open-Meteo, NASA POWER and Meteostat terms are respected and attributed.
  Meteostat data is used for non-commercial verification only.
* **Environmental justice:** a forecast helps people protect themselves, but it does not reduce emissions.
  It must not be used as an excuse to delay action on the causes.

## 3.5 Future improvements

1. Use a **live weather forecast** for tomorrow (the experiment shows up to 9% lower error).
2. Train and verify on **ground monitors**: US Consulate Lahore, PAQI and Punjab EPA stations.
3. Add **crop-fire counts** (NASA FIRMS satellite fires in Punjab) and a boundary-layer-height feature.
4. Forecast **2–3 days ahead**, and by neighbourhood.
5. Deliver alerts by **SMS / WhatsApp in Urdu**, and build a public dashboard.
6. Retrain automatically each month, and track forecast skill live.
7. With more seasons, retry sequence models (LSTM / temporal CNN) against the tree models.

## References

1. US EPA (2024). *Final Updates to the Air Quality Index for Particulate Matter*; 40 CFR Part 58,
   Appendix G (PM2.5 AQI breakpoints).
2. Copernicus Atmosphere Monitoring Service (CAMS) global atmospheric composition forecasts, via the
   Open-Meteo Air Quality API.
3. NASA Langley Research Center, POWER Project (Prediction Of Worldwide Energy Resources).
4. Meteostat, hourly observations, WMO station 41640 Lahore Airport.
5. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
6. Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *NeurIPS*.
7. Breiman, L. (2001). Random Forests. *Machine Learning* 45, 5–32.
