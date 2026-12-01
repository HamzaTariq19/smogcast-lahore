"""Figures for exploratory analysis and results (PNG). Fixed categorical colour order,
neutral text, light gridlines; AQI bands use the official EPA category colours."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import aqi, config  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# EPA AQI colours (Good .. Hazardous), lightened for background bands.
AQI_COLORS = ["#00e400", "#ffff00", "#ff7e00", "#ff0000", "#8f3f97", "#7e0023"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
})


def _save(fig, name: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _aqi_bands(ax, ymax: float, labels: bool = True):
    for (lo, hi, _, _, name), col in zip(config.AQI_BREAKPOINTS, AQI_COLORS):
        if lo > ymax:
            break
        ax.axhspan(lo, min(hi, ymax), color=col, alpha=0.10, linewidth=0, zorder=0)
        if labels and (min(hi, ymax) - lo) > ymax * 0.06:
            ax.text(1.005, (lo + min(hi, ymax)) / 2, name, transform=ax.get_yaxis_transform(),
                    fontsize=7, color=INK2, va="center")


# ------------------------------------------------------------------------------- EDA
def timeseries(daily: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ymax = 300
    _aqi_bands(ax, ymax)
    ax.plot(daily.index, daily["pm2_5"], color=PALETTE[0], lw=1)
    ax.axvline(pd.Timestamp(config.TEST_START), color=INK2, ls="--", lw=1)
    ax.text(pd.Timestamp(config.TEST_START), ymax * 0.95, "  test period →", color=INK2,
            fontsize=8, va="top")
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
    ax.set_title("Lahore daily PM2.5, Aug 2022 – Nov 2026: smog returns every winter")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, "01_daily_pm25_timeseries.png")


def seasonality(daily: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    data = [daily.loc[daily.index.month == m, "pm2_5"].dropna() for m in range(1, 13)]
    _aqi_bands(ax, 300, labels=False)
    bp = ax.boxplot(data, tick_labels=months, patch_artist=True, widths=0.6,
                    medianprops={"color": INK}, flierprops={"markersize": 2, "alpha": 0.5})
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(PALETTE[1] if (i + 1) in config.SMOG_MONTHS else PALETTE[0])
        box.set_alpha(0.75)
    ax.set_ylim(0, 300)
    ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
    ax.set_title("Smog season: October to January (orange) is 2-4× dirtier than spring")
    return _save(fig, "02_monthly_seasonality.png")


def weather_relationships(daily: pd.DataFrame) -> Path:
    nxt = daily["pm2_5"].shift(-1)
    pairs = [("temp_c", "Air temperature (°C)"), ("night_wind_ms", "Night wind speed (m/s)"),
             ("rel_humidity", "Relative humidity (%)"), ("pressure_kpa", "Surface pressure (kPa)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, (col, label) in zip(axes, pairs):
        ok = daily[col].notna() & nxt.notna()
        smog = daily.index.month.isin(config.SMOG_MONTHS)
        ax.scatter(daily.loc[ok & ~smog, col], nxt[ok & ~smog], s=6, color=PALETTE[0],
                   alpha=0.5, label="Feb–Sep")
        ax.scatter(daily.loc[ok & smog, col], nxt[ok & smog], s=6, color=PALETTE[1], alpha=0.6,
                   label="Oct–Jan")
        r = daily.loc[ok, col].corr(nxt[ok])
        ax.set_title(f"{label}\nr = {r:+.2f}", fontsize=9)
    axes[0].set_ylabel("Next-day PM2.5 (µg/m³)")
    axes[0].legend(loc="upper right", fontsize=7, markerscale=2)
    fig.suptitle("Cold, calm, high-pressure days are followed by dirtier air", fontweight="bold",
                 y=1.06)
    return _save(fig, "03_weather_vs_next_day_pm25.png")


def weather_crosscheck(table: pd.DataFrame, wx_daily: pd.DataFrame, st_daily: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, (col, label) in zip(axes, [("temp_c", "Temperature (°C)"),
                                       ("wind_speed_ms", "Wind speed (m/s)")]):
        j = pd.concat([wx_daily[col], st_daily[col]], axis=1, keys=["p", "s"]).dropna()
        ax.scatter(j["s"], j["p"], s=5, color=PALETTE[0], alpha=0.5)
        lo, hi = min(j.min()), max(j.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, ls="--", lw=1)
        r = table.set_index("variable").loc[label, "correlation"]
        ax.set_title(f"{label}: r = {r:.2f}", fontsize=9)
        ax.set_xlabel("Lahore Airport station (measured)")
        ax.set_ylabel("NASA POWER (gridded)")
    fig.suptitle("NASA POWER weather agrees with the airport station", fontweight="bold", y=1.04)
    return _save(fig, "04_weather_crosscheck.png")


# ------------------------------------------------------------------------- results
def model_comparison(table: pd.DataFrame) -> Path:
    t = table.sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(t) + 1))
    colors = [INK2 if "baseline" in m else PALETTE[0] for m in t["model"]]
    ax.barh(t["model"], t["MAE"], color=colors, height=0.6)
    for i, (mae, skill) in enumerate(zip(t["MAE"], t["skill_vs_persistence"])):
        tag = "" if abs(skill) < 1e-9 else f"  ({skill:+.0%} vs persistence)"
        ax.text(mae + 0.2, i, f"{mae:.2f}{tag}", va="center", fontsize=8)
    ax.set_xlim(0, t["MAE"].max() * 1.45)
    ax.set_xlabel("Mean absolute error on the test period (µg/m³), lower is better")
    ax.set_title("Test period (Aug 2025 – Nov 2026): every ML model is compared to baselines (grey)")
    ax.grid(axis="y", visible=False)
    return _save(fig, "05_model_comparison.png")


def forecast_vs_actual(test: pd.DataFrame, pred, low, high, trigger: float, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    idx = test["target_date"]
    _aqi_bands(ax, 300)
    ax.fill_between(idx, low, high, color=PALETTE[0], alpha=0.18, linewidth=0,
                    label="80% forecast range")
    ax.plot(idx, test["target_pm25_next_day"], color=INK, lw=1.2, label="Actual")
    ax.plot(idx, pred, color=PALETTE[0], lw=1.4, label=f"Forecast ({name})")
    ax.axhline(trigger, color=PALETTE[7], ls="--", lw=1)
    ax.text(idx.iloc[0], trigger + 3, f"alert trigger {trigger:.1f}", color=PALETTE[7], fontsize=7)
    ax.set_ylim(0, 300)
    ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
    ax.set_title("Next-day forecasts on unseen data, Aug 2025 – Nov 2026")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, "06_forecast_vs_actual_test.png")


def alert_tradeoff(curve: pd.DataFrame, chosen_point: dict, persistence_point: dict) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(curve["false_alarms"], curve["recall"], marker="o", ms=3, color=PALETTE[0],
            label="Selected model, different triggers")
    ax.scatter([chosen_point["false_alarms"]], [chosen_point["recall"]], s=80, color=PALETTE[7],
               zorder=5, label=f"Chosen trigger {chosen_point['trigger_pm25']:.1f} µg/m³")
    ax.scatter([persistence_point["false_alarms"]], [persistence_point["recall"]], s=60,
               marker="s", color=INK2, zorder=5, label="Persistence baseline")
    ax.axhline(config.ALERT_RECALL_TARGET, color=INK2, ls=":", lw=1)
    ax.text(ax.get_xlim()[1], config.ALERT_RECALL_TARGET + 0.01, "recall target (training)",
            ha="right", fontsize=7, color=INK2)
    ax.set_xlabel("False alarms in test period (days)")
    ax.set_ylabel("Share of smog-alert days caught (recall)")
    ax.set_title("Catching more smog days costs more false alarms")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "07_alert_tradeoff.png")


def category_confusion(y, p) -> Path:
    from sklearn.metrics import confusion_matrix
    labels = ["Good", "Moderate", "Sensitive", "Unhealthy", "Very Unh.", "Hazardous"]
    cy, cp = aqi.category_index(y), aqi.category_index(p)
    present = sorted(set(cy) | set(cp))
    cm = confusion_matrix(cy, cp, labels=present)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(present)), [labels[i] for i in present], rotation=30, ha="right")
    ax.set_yticks(range(len(present)), [labels[i] for i in present])
    for i in range(len(present)):
        for j in range(len(present)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else INK)
    ax.set_xlabel("Forecast AQI category")
    ax.set_ylabel("Actual AQI category")
    ax.set_title("AQI category: forecast vs actual (test)")
    return _save(fig, "08_aqi_category_confusion.png")


def importance(imp: pd.DataFrame, top: int = 12) -> Path:
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.38 * top + 1))
    ax.barh(t["feature"], t["mae_increase"], xerr=t["std"], color=PALETTE[0], height=0.6,
            error_kw={"ecolor": INK2, "lw": 1})
    ax.set_xlabel("Increase in test MAE when the feature is shuffled (µg/m³)")
    ax.set_title("What the model relies on most")
    ax.grid(axis="y", visible=False)
    return _save(fig, "09_feature_importance.png")


def walk_forward(table: pd.DataFrame, chosen: str) -> Path:
    keep = list(dict.fromkeys(["Persistence (baseline)", "Ridge regression", "Gradient boosting",
                               "Ensemble (ridge + boosting)", chosen]))
    t = table[table["model"].isin(keep)]
    seasons = list(dict.fromkeys(t["season"]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(keep)
    for k, m in enumerate(keep):
        vals = [t[(t.season == s) & (t.model == m)]["MAE"].mean() for s in seasons]
        color = INK2 if "baseline" in m else PALETTE[k]
        ax.bar(np.arange(len(seasons)) + k * w - 0.4 + w / 2, vals, width=w, color=color,
               label=m + (" (selected)" if m == chosen else ""),
               edgecolor=INK if m == chosen else "none", linewidth=1.2 if m == chosen else 0)
    ax.set_xticks(range(len(seasons)), [s + ("*" if s.startswith("2026") else "")
                                        for s in seasons])
    ax.set_ylabel("MAE in the season (µg/m³)")
    ax.set_title("Each smog season forecast using only earlier data")
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.text(1, -0.33, "* 2026/27: Oct–Nov only (season in progress)", transform=ax.transAxes,
            ha="right", fontsize=7, color=INK2)
    return _save(fig, "10_walk_forward_seasons.png")
