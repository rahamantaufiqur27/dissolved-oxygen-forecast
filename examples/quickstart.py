"""Quick start: train and score the forecaster on synthetic stream records.

    python examples/quickstart.py

Nothing is downloaded. The records are synthetic: oxygen follows saturation at
the water temperature minus a slowly wandering biological deficit. The scores
show the workflow, and say nothing about real streams.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from doforecast import evaluate, features, models

HORIZON = 3


def synthetic_site(seed: int, years: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2015-01-01", periods=365 * years, freq="D")
    day = index.day_of_year.to_numpy()
    weather, deficit = np.zeros(len(index)), np.zeros(len(index))
    for i in range(1, len(index)):
        weather[i] = 0.85 * weather[i - 1] + rng.normal(0, 1.2)
        deficit[i] = 0.9 * deficit[i - 1] + rng.normal(0, 0.25)
    temp = 17 - 10 * np.cos(2 * np.pi * day / 365.25) + weather
    oxygen = features.oxygen_saturation(temp) - (2.5 + 0.3 * seed + 0.08 * temp + deficit)
    flow = np.exp(3 + 0.5 * np.sin(2 * np.pi * day / 365.25) + rng.normal(0, 0.2, len(index)))
    return pd.DataFrame({"do_min": oxygen.clip(0), "temp": temp, "flow": flow}, index=index)


def main() -> None:
    records = {f"site-{i}": synthetic_site(i) for i in range(6)}
    table = features.build_many(records, HORIZON)
    training = table[table["date"] < "2018-01-01"]
    calibration = table[(table["date"] >= "2018-01-01") & (table["date"] < "2019-01-01")]
    test = table[table["date"] >= "2019-01-01"]
    print(f"{len(training):,} training rows, {len(calibration):,} calibration rows, {len(test):,} test rows")

    forecaster = models.Forecaster(HORIZON).fit(training, calibration, max_iter=120, min_samples_leaf=20)
    damped = models.DampedAnomaly.fit(training, models.Climatology.fit(training))
    truth = test["target"]
    print(f"\nMean absolute error, {HORIZON} days ahead (mg/L):")
    print(f"  persistence      {evaluate.mae(truth, models.persistence(test)):.3f}")
    print(f"  damped anomaly   {evaluate.mae(truth, damped.predict(test)):.3f}")
    print(f"  machine learning {evaluate.mae(truth, forecaster.predict(test)):.3f}")

    lower, upper = forecaster.interval(test, coverage=0.9)
    print(f"90% interval: +/-{forecaster.half_width(0.9):.2f} mg/L, "
          f"covers {evaluate.coverage(truth, lower, upper):.1%} of outcomes")

    # A live forecast uses the most recent day with a reading.
    record = records["site-5"].loc[:"2019-08-15"]
    row = features.latest(record, HORIZON)
    low, high = forecaster.interval(row, 0.9)
    print(f"\nsite-5 on {row['date'].iloc[0].date()}: minimum today {row['do_0'].iloc[0]:.1f} mg/L")
    print(f"  forecast for {HORIZON} days ahead: {forecaster.predict(row)[0]:.1f} mg/L "
          f"({low[0]:.1f} to {high[0]:.1f}), chance below {features.LOW_OXYGEN:.0f} mg/L "
          f"{forecaster.probability_low(row)[0]:.0%}")


if __name__ == "__main__":
    main()
