# Deliverable 1: Project Requirements Specification

## 1.1 Problem statement

Lahore has some of the worst winter air pollution of any large city. Every October–January, cold and calm
weather traps smoke from vehicles, industry, brick kilns and crop-stubble burning near the ground, and PM2.5
(fine particles under 2.5 µm) rises to levels that harm everyone's health. In this project's data, the
daily mean PM2.5 averages about 140 µg/m³ in January, compared with 36 µg/m³ in April, and each winter has
35–42 days rated *Very Unhealthy* or worse on the US AQI.

People usually learn that the air is bad only once it already is. Schools, hospitals, parents, outdoor
workers and people with asthma need a **warning one day ahead**, so they can act in advance: keep children
indoors, reschedule outdoor work, or keep medication ready.

**Goal:** an AI system that, every evening, forecasts tomorrow's average PM2.5 in Lahore, converts it to the
AQI and health advice, and issues a smog alert for dangerous days.

## 1.2 Objectives and success criteria

| ID | Objective | Measurable criterion |
|---|---|---|
| O-1 | Forecast tomorrow's daily mean PM2.5 | Test MAE at least 10% lower than the persistence baseline ("tomorrow = today") |
| O-2 | Get the AQI category right | Higher category accuracy than persistence; ≥ 95% within one category |
| O-3 | Warn of Very Unhealthy+ days (PM2.5 ≥ 125.5) | Recall ≥ 80% on the test period, with fewer false alarms than persistence at the same recall |
| O-4 | Communicate uncertainty | An "80% likely range" whose real test coverage is at least 80% |
| O-5 | Compare approaches fairly | ≥ 5 ML models + 2 baselines, one chronological protocol, written selection rule |
| O-6 | Be reproducible and runnable on a laptop | One command reproduces every number; full run < 5 minutes on a CPU |

## 1.3 Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | Download the raw data from public sources, recording URLs and download time. |
| FR-2 | Validate and clean the data (ranges, duplicates, missing hours, model dropouts) and report what was removed. |
| FR-3 | Produce a forecast of tomorrow's PM2.5 using only information available by the end of today. |
| FR-4 | Convert the forecast to the US EPA AQI, category and plain-language health advice. |
| FR-5 | Issue a smog alert when the forecast exceeds a calibrated trigger. |
| FR-6 | Provide an 80% forecast range. |
| FR-7 | Forecast for any past day in the data, and show the real outcome for comparison. |
| FR-8 | Save the trained model with its feature list, alert trigger and library version. |

## 1.4 Constraints

* **Data:** only free, key-less public data. Ground monitors (US Consulate, PAQI) either need API keys or
  could not be reached, so pollution comes from the CAMS atmospheric model via Open-Meteo.
* **Size:** about 1,100 training days and 3 smog seasons is small for deep learning.
* **Time:** no shuffling, and no information from the forecast day may be used.
* **Compute:** must train in minutes on a normal CPU laptop, with no GPU.
* **Interpretability:** health authorities must be able to see what drives a forecast.
* **Asymmetric errors:** a missed dangerous day (people exposed) is worse than a false alarm
  (an unnecessary precaution).

## 1.5 Assumptions

1. CAMS PM2.5 captures the day-to-day and seasonal pattern of Lahore's air quality, even if it
   underestimates the highest street-level peaks.
2. NASA POWER weather at the city-centre grid point represents Lahore's weather. This was checked against
   the airport station: temperature r = 0.97.
3. A forecast issued at the end of day D is useful for day D+1. In practice it would be issued in the evening.
4. US EPA AQI breakpoints (2024 revision) are an appropriate, widely understood scale.
5. The alert threshold "Very Unhealthy" (PM2.5 ≥ 125.5 µg/m³, AQI > 200) is where public action is clearly
   justified.

## 1.6 Dataset justification

| Need | Source chosen | Why |
|---|---|---|
| Long, hourly, gap-free pollution history | Open-Meteo / CAMS global (Aug 2022 – Nov 2026) | Free and key-less; 5 smog seasons; 0.4% missing; includes 8 pollutants |
| Weather drivers of smog | NASA POWER hourly | Free, key-less, completely gap-free at the same location and hours |
| Ground truth for weather | Meteostat, Lahore Airport (WMO 41640) | Real measurements to verify the gridded weather |

Alternatives considered: OpenAQ and US Consulate monitors (real sensors, but they need API keys or were not
reachable from the build environment, and they have long gaps). Kaggle snapshots (not reproducible or
traceable). A single combined CSV from Zenodo (the same CAMS source, but without weather).

## 1.7 Expected outcomes

* A Python package that downloads, cleans, models and forecasts, plus a command-line forecaster.
* A model that measurably beats both baselines on a season it never saw.
* A calibrated alert, an honest uncertainty range, and a clear account of what the model relies on.
* Documented limitations and ethical risks, and a roadmap toward an operational early-warning service.
