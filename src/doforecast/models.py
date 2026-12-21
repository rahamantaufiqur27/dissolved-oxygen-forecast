"""The forecasting model, the baselines it has to beat, and honest error bars.

Baselines
    persistence       tomorrow's minimum equals today's. Hard to beat at one day.
    climatology       the site's usual value for that time of year, from the
                      training years only.
    damped anomaly    today's departure from the usual value, shrunk toward
                      zero as the horizon grows. The classical statistical
                      forecast, and the one that matters.

Model
    Gradient-boosted regression trees (scikit-learn's histogram
    implementation) trained on all sites at once. The model predicts the
    change from today's value, so it starts from persistence and learns
    corrections. It uses no site identity, which is what lets it forecast at a
    site it has never seen.

Prediction intervals
    Split conformal prediction: the model's absolute errors on a held-out
    calibration year give the interval half-width. If the future resembles the
    calibration year, the interval covers the truth at the stated rate without
    any distributional assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURES, LOW_OXYGEN


def persistence(table: pd.DataFrame) -> np.ndarray:
    return table["do_0"].to_numpy(dtype=float)


@dataclass
class Climatology:
    """A site's smoothed day-of-year mean, learned from training years."""
    table: pd.DataFrame = field(default_factory=pd.DataFrame)        # site x day-of-year

    @classmethod
    def fit(cls, training: pd.DataFrame, window: int = 15) -> "Climatology":
        day = pd.to_datetime(training["date"]).dt.day_of_year.clip(upper=365)
        means = training.assign(day=day).groupby(["site", "day"])["do_0"].mean().unstack("day")
        means = means.reindex(columns=range(1, 366))
        # circular smoothing so 31 December and 1 January agree
        wrapped = pd.concat([means.iloc[:, -window:], means, means.iloc[:, :window]], axis=1)
        smooth = wrapped.T.rolling(2 * window + 1, center=True, min_periods=5).mean().T
        return cls(smooth.iloc[:, window:-window].set_axis(range(1, 366), axis=1))

    def at(self, sites, dates) -> np.ndarray:
        day = pd.to_datetime(pd.Series(dates)).dt.day_of_year.clip(upper=365).to_numpy()
        sites = np.asarray(sites)
        values = np.full(len(sites), np.nan)
        known = pd.Index(sites).isin(self.table.index)
        if known.any():
            rows = self.table.index.get_indexer(sites[known])
            values[known] = self.table.to_numpy()[rows, day[known] - 1]
        return values


@dataclass
class DampedAnomaly:
    """Forecast = usual value on the target day + phi * (today's value - usual value today)."""
    climatology: Climatology
    phi: float = 1.0

    @classmethod
    def fit(cls, training: pd.DataFrame, climatology: Climatology) -> "DampedAnomaly":
        now = training["do_0"].to_numpy() - climatology.at(training["site"], training["date"])
        later = training["target"].to_numpy() - climatology.at(training["site"], training["target_date"])
        keep = np.isfinite(now) & np.isfinite(later)
        phi = float(np.dot(now[keep], later[keep]) / np.dot(now[keep], now[keep])) if keep.any() else 1.0
        return cls(climatology, phi)

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        usual_now = self.climatology.at(table["site"], table["date"])
        usual_later = self.climatology.at(table["site"], table["target_date"])
        forecast = usual_later + self.phi * (table["do_0"].to_numpy() - usual_now)
        return np.where(np.isfinite(forecast), forecast, table["do_0"].to_numpy())   # unknown site: persistence


@dataclass
class Forecaster:
    """Gradient-boosted forecast of the daily minimum, with conformal intervals."""
    horizon: int
    model: HistGradientBoostingRegressor | None = None
    residuals: np.ndarray = field(default_factory=lambda: np.array([]))

    def fit(self, training: pd.DataFrame, calibration: pd.DataFrame | None = None, seed: int = 0,
            **params) -> "Forecaster":
        settings = {"max_iter": 300, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 200,
                    "l2_regularization": 1.0, "random_state": seed, **params}
        self.model = HistGradientBoostingRegressor(**settings)
        self.model.fit(training[FEATURES], training["target"] - training["do_0"])
        if calibration is not None and len(calibration):
            self.residuals = np.sort(np.abs(calibration["target"].to_numpy() - self.predict(calibration)))
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        change = self.model.predict(table[FEATURES])
        return np.clip(table["do_0"].to_numpy(dtype=float) + change, 0.0, None)

    def half_width(self, coverage: float = 0.9) -> float:
        """Conformal half-width: the finite-sample-corrected quantile of calibration errors."""
        n = len(self.residuals)
        if n == 0:
            raise ValueError("no calibration data: fit with a calibration table first")
        rank = min(n - 1, int(np.ceil((n + 1) * coverage)) - 1)
        return float(self.residuals[rank])

    def interval(self, table: pd.DataFrame, coverage: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        centre, width = self.predict(table), self.half_width(coverage)
        return np.clip(centre - width, 0.0, None), centre + width

    def probability_low(self, table: pd.DataFrame, threshold: float = LOW_OXYGEN) -> np.ndarray:
        """Chance the minimum falls below ``threshold``, from the calibration error distribution.

        The share of calibration errors that would have put the truth below
        the threshold, treating errors as symmetric.
        """
        if len(self.residuals) == 0:
            raise ValueError("no calibration data: fit with a calibration table first")
        margin = self.predict(table) - threshold
        beyond = 1.0 - np.searchsorted(self.residuals, np.abs(margin), side="left") / len(self.residuals)
        return np.where(margin >= 0, 0.5 * beyond, 1.0 - 0.5 * beyond)
