"""SmogCast Lahore - next-day PM2.5 / AQI forecasting and smog alerts."""

__version__ = "1.0.0"

import warnings as _warnings

# Harmless scikit-learn/joblib message raised by random forests running in parallel
# (n_jobs=-1) with some library versions; it does not affect results.
_warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed.*",
                         category=UserWarning)
