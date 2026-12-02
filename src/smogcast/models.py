"""Forecasting models: two non-learning baselines and five machine-learning candidates.

All candidates follow the scikit-learn API (fit / predict on a feature DataFrame) so they can
be cross-validated and compared identically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


class Persistence(BaseEstimator, RegressorMixin):
    """Baseline 1: tomorrow = today. Hard to beat because smog changes slowly."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["pm25_today"], dtype=float)


class SeasonalClimatology(BaseEstimator, RegressorMixin):
    """Baseline 2: tomorrow = the usual level for that time of year (15-day smoothed mean of
    the training data by day of year). Knows the season but not today's conditions."""

    def __init__(self, window: int = 15):
        self.window = window

    def fit(self, X, y):
        doy = (X.index + pd.Timedelta(days=1)).day_of_year
        means = pd.Series(np.asarray(y), index=doy).groupby(level=0).mean()
        full = means.reindex(range(1, 367)).interpolate(limit_direction="both")
        padded = pd.concat([full.iloc[-self.window:], full, full.iloc[:self.window]])
        smooth = padded.rolling(self.window, center=True, min_periods=1).mean()
        self.table_ = smooth.iloc[self.window:-self.window]
        self.table_.index = range(1, 367)
        return self

    def predict(self, X):
        doy = (X.index + pd.Timedelta(days=1)).day_of_year
        return self.table_.reindex(doy).to_numpy()


class AverageEnsemble(BaseEstimator, RegressorMixin):
    """Simple average of several models: often more stable than any single one."""

    def __init__(self, members: tuple = ()):
        self.members = members

    def fit(self, X, y):
        self.fitted_ = [clone(m).fit(X, y) for m in self.members]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.fitted_], axis=0)


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def random_forest():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                 random_state=RANDOM_STATE, n_jobs=-1)


def gradient_boosting():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.0,
                                         random_state=RANDOM_STATE)


def neural_network():
    return make_pipeline(StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=3000,
                                      early_stopping=True, random_state=RANDOM_STATE))


def candidates() -> dict:
    """Name -> unfitted model. Baselines are listed first."""
    return {
        "Persistence (baseline)": Persistence(),
        "Seasonal average (baseline)": SeasonalClimatology(),
        "Ridge regression": ridge(),
        "Random forest": random_forest(),
        "Gradient boosting": gradient_boosting(),
        "Neural network (MLP)": neural_network(),
        "Ensemble (ridge + boosting)": AverageEnsemble(members=(ridge(), gradient_boosting())),
    }


BASELINES = ("Persistence (baseline)", "Seasonal average (baseline)")

# Small hyperparameter grids, searched with time-series cross-validation on the training
# period only (the test period is never used for tuning).
TUNING_GRIDS = {
    "Ridge regression": {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]},
    "Random forest": {"min_samples_leaf": [1, 3, 10], "max_features": [0.3, 0.5, 1.0]},
    "Gradient boosting": {"learning_rate": [0.03, 0.05, 0.1], "max_leaf_nodes": [7, 15, 31]},
    "Neural network (MLP)": {"mlpregressor__hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
                             "mlpregressor__alpha": [1e-3, 1e-2, 1e-1]},
}


def quantile_models() -> dict:
    """Lower (10th) and upper (90th) percentile models for an 80% forecast range."""
    def q(alpha):
        return HistGradientBoostingRegressor(loss="quantile", quantile=alpha, max_iter=300,
                                             learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=20, random_state=RANDOM_STATE)
    return {"low": q(0.10), "high": q(0.90)}
