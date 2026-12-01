"""Time-aware evaluation: never shuffle, never train on the future.

* ``time_series_cv``   - expanding-window CV inside the training period (model selection,
                         tuning, alert-threshold calibration).
* ``holdout``          - fit on the training period, score once on the untouched test period.
* ``walk_forward``     - for each smog season, train on everything before it and test on it.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score

from . import aqi, config
from .features import TARGET


# ------------------------------------------------------------------------- metrics
def regression_scores(y, p, persistence=None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "R2": r2_score(y, p), "bias": float(np.mean(p - y))}
    if persistence is not None:
        out["skill_vs_persistence"] = 1 - out["MAE"] / mean_absolute_error(y, persistence)
    cy, cp = aqi.category_index(y), aqi.category_index(p)
    out["category_accuracy"] = float(np.mean(cy == cp))
    out["category_within_one"] = float(np.mean(np.abs(cy - cp) <= 1))
    return out


def alert_scores(y, p, trigger: float, threshold: float = config.ALERT_THRESHOLD_PM25) -> dict:
    """An alert is issued when the forecast >= trigger; it was needed when actual >= threshold."""
    actual = np.asarray(y) >= threshold
    issued = np.asarray(p) >= trigger
    return {"trigger_pm25": float(trigger), "alert_days": int(actual.sum()),
            "alerts_issued": int(issued.sum()),
            "caught": int((actual & issued).sum()), "missed": int((actual & ~issued).sum()),
            "false_alarms": int((~actual & issued).sum()),
            "recall": recall_score(actual, issued, zero_division=0),
            "precision": precision_score(actual, issued, zero_division=0),
            "f1": f1_score(actual, issued, zero_division=0)}


# ----------------------------------------------------------------- cross-validation
def tscv(n_splits: int = config.VALIDATION_SPLITS) -> TimeSeriesSplit:
    return TimeSeriesSplit(n_splits=n_splits)


def time_series_cv(models: dict, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Expanding-window CV. Returns per-model mean scores and out-of-fold predictions."""
    rows, oof = [], {}
    for name, model in models.items():
        preds = pd.Series(np.nan, index=X.index)
        maes = []
        for tr, va in tscv().split(X):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            preds.iloc[va] = m.predict(X.iloc[va])
            maes.append(mean_absolute_error(y.iloc[va], preds.iloc[va]))
        oof[name] = preds
        rows.append({"model": name, "cv_MAE": float(np.mean(maes)), "cv_MAE_std": float(np.std(maes))})
    return pd.DataFrame(rows), oof


def tune(models: dict, grids: dict, X, y) -> tuple[dict, pd.DataFrame]:
    """Grid search with time-series CV on the training period only. Returns tuned models."""
    tuned, rows = dict(models), []
    for name, grid in grids.items():
        gs = GridSearchCV(clone(models[name]), grid, cv=tscv(),
                          scoring="neg_mean_absolute_error").fit(X, y)
        default = -cross_val_score(clone(models[name]), X, y, cv=tscv(),
                                   scoring="neg_mean_absolute_error").mean()
        tuned[name] = gs.best_estimator_
        rows.append({"model": name, "default_cv_MAE": default, "tuned_cv_MAE": -gs.best_score_,
                     "best_params": str({k.split("__")[-1]: v for k, v in gs.best_params_.items()})})
    # Rebuild the ensemble from the tuned members.
    if "Ensemble (ridge + boosting)" in tuned:
        from .models import AverageEnsemble
        tuned["Ensemble (ridge + boosting)"] = AverageEnsemble(
            members=(clone(tuned["Ridge regression"]), clone(tuned["Gradient boosting"])))
    return tuned, pd.DataFrame(rows)


def select_model(cv_table: pd.DataFrame, baselines=()) -> tuple[str, str]:
    """Lowest validation MAE wins; if a simpler model is within 2% of it, prefer the simpler
    one (ridge < boosting < forest < ensemble < neural network)."""
    order = ["Ridge regression", "Gradient boosting", "Random forest",
             "Ensemble (ridge + boosting)", "Neural network (MLP)"]
    t = cv_table[~cv_table["model"].isin(baselines)].set_index("model")
    best = t["cv_MAE"].min()
    close = [m for m in order if m in t.index and t.loc[m, "cv_MAE"] <= best * 1.02]
    chosen = close[0]
    reason = (f"best validation MAE {best:.2f} µg/m³ ({t['cv_MAE'].idxmin()}); "
              f"{len(close)} model(s) within 2% of it; '{chosen}' is the simplest of those.")
    return chosen, reason


def calibrate_trigger(y, p, target_recall: float = config.ALERT_RECALL_TARGET,
                      threshold: float = config.ALERT_THRESHOLD_PM25) -> float:
    """Highest forecast trigger whose recall on (out-of-fold) training predictions reaches
    the target. A higher trigger means fewer false alarms, so we take the highest that is
    still safe enough."""
    y, p = np.asarray(y), np.asarray(p)
    mask = ~np.isnan(p)
    y, p = y[mask], p[mask]
    for trig in np.arange(threshold, 60, -0.5):
        if recall_score(y >= threshold, p >= trig, zero_division=0) >= target_recall:
            return float(trig)
    return 60.0


def alert_tradeoff(y, p, triggers=None) -> pd.DataFrame:
    triggers = np.arange(80, 160.5, 2.5) if triggers is None else triggers
    return pd.DataFrame([alert_scores(y, p, t) for t in triggers])


# ------------------------------------------------------------------- holdout / walk
def holdout(models: dict, train: pd.DataFrame, test: pd.DataFrame, cols: list[str]):
    """Fit each model on the training period, predict the test period."""
    preds, rows = {}, []
    for name, model in models.items():
        t0 = time.perf_counter()
        m = clone(model).fit(train[cols], train[TARGET])
        fit_s = time.perf_counter() - t0
        p = m.predict(test[cols])
        preds[name] = p
        rows.append({"model": name, **regression_scores(test[TARGET], p, test["pm25_today"]),
                     "fit_seconds": fit_s})
    return pd.DataFrame(rows), preds


def smog_seasons(index: pd.DatetimeIndex) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """(label, start, end) for each Oct-Jan season fully or partly inside the index."""
    out = []
    for year in range(index.min().year, index.max().year + 1):
        start, end = pd.Timestamp(f"{year}-10-01"), pd.Timestamp(f"{year + 1}-01-31")
        if start >= index.min() + pd.Timedelta(days=365) and start <= index.max():
            out.append((f"{year}/{str(year + 1)[-2:]}", start, min(end, index.max())))
    return out


def walk_forward(models: dict, frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """For each season: train on all days before it, test on that season."""
    rows = []
    for label, start, end in smog_seasons(frame.index):
        train = frame.loc[: start - pd.Timedelta(days=1)]
        test = frame.loc[start:end]
        if len(test) < 30:
            continue
        for name, model in models.items():
            p = clone(model).fit(train[cols], train[TARGET]).predict(test[cols])
            rows.append({"season": label, "model": name, "days": len(test),
                         "train_days": len(train),
                         "MAE": mean_absolute_error(test[TARGET], p),
                         "skill_vs_persistence": 1 - mean_absolute_error(test[TARGET], p)
                         / mean_absolute_error(test[TARGET], test["pm25_today"])})
    return pd.DataFrame(rows)


def importance(model, X, y, n_repeats: int = 20) -> pd.DataFrame:
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=config.RANDOM_STATE,
                               scoring="neg_mean_absolute_error")
    return (pd.DataFrame({"feature": X.columns, "mae_increase": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("mae_increase", ascending=False).reset_index(drop=True))


def conformal_margin(quantile_models: dict, train: pd.DataFrame, cols: list[str],
                     coverage: float = 0.80, calib_days: int = 365) -> float:
    """Split-conformal correction for the forecast range (conformalized quantile regression).

    Fit the 10th/90th-percentile models on the training period minus its last ``calib_days``
    days, measure how far the true values fall outside the raw range on those held-out days,
    and return the margin that makes the range cover ``coverage`` of them. Adding this margin
    to both ends gives a range with (approximately) the promised coverage.
    """
    fit, cal = train.iloc[:-calib_days], train.iloc[-calib_days:]
    lo = clone(quantile_models["low"]).fit(fit[cols], fit[TARGET]).predict(cal[cols])
    hi = clone(quantile_models["high"]).fit(fit[cols], fit[TARGET]).predict(cal[cols])
    y = cal[TARGET].to_numpy()
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(scores, level, method="higher"))
