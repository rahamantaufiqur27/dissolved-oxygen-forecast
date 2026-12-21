"""Turning a site's daily record into forecasting examples.

Every example is built only from what was known on the day the forecast is
issued. The target is the daily minimum dissolved oxygen ``horizon`` days
later.

Oxygen saturation
    Cold water holds more oxygen than warm water. The saturation
    concentration at sea level is computed from temperature with the
    Benson and Krause (1984) equation that USGS uses. The gap between
    saturation and the measured minimum (the deficit) is how hard biology is
    pulling oxygen out of the water, and it is a better-behaved quantity to
    carry forward than oxygen itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOW_OXYGEN = 5.0          # mg/L: a common aquatic-life criterion for the daily minimum
HORIZONS = (1, 3, 7)


def oxygen_saturation(temp_c) -> np.ndarray:
    """Dissolved-oxygen saturation in fresh water at one atmosphere, mg/L (Benson and Krause, 1984)."""
    kelvin = np.asarray(temp_c, dtype=float) + 273.15
    log_do = (-139.34411 + 1.575701e5 / kelvin - 6.642308e7 / kelvin ** 2
              + 1.243800e10 / kelvin ** 3 - 8.621949e11 / kelvin ** 4)
    return np.exp(log_do)


def build(record: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per day on which a forecast could be issued, with its target ``horizon`` days ahead.

    ``record`` must be on a continuous daily calendar (missing days present as NaN),
    with columns do_min, temp and flow.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least one day")
    do, temp = record["do_min"], record["temp"]
    flow = np.log1p(record["flow"].clip(lower=0))
    saturation = pd.Series(oxygen_saturation(temp), index=record.index)
    day = record.index.day_of_year.to_numpy()

    out = pd.DataFrame(index=record.index)
    out["do_0"] = do
    for lag in (1, 2, 3, 6):
        out[f"do_lag{lag}"] = do.shift(lag)
    out["do_mean7"] = do.rolling(7, min_periods=4).mean()
    out["do_min7"] = do.rolling(7, min_periods=4).min()
    out["do_mean30"] = do.rolling(30, min_periods=15).mean()
    out["do_std30"] = do.rolling(30, min_periods=15).std()
    out["do_change1"] = do - do.shift(1)
    out["do_change3"] = do - do.shift(3)
    out["temp_0"] = temp
    out["temp_change1"] = temp - temp.shift(1)
    out["temp_change3"] = temp - temp.shift(3)
    out["temp_mean7"] = temp.rolling(7, min_periods=4).mean()
    out["saturation"] = saturation
    out["deficit"] = saturation - do
    out["deficit_mean7"] = out["deficit"].rolling(7, min_periods=4).mean()
    out["flow_0"] = flow
    out["flow_change1"] = flow - flow.shift(1)
    out["flow_change3"] = flow - flow.shift(3)
    out["flow_vs_30"] = flow - flow.rolling(30, min_periods=15).mean()
    out["season_sin"] = np.sin(2 * np.pi * day / 365.25)
    out["season_cos"] = np.cos(2 * np.pi * day / 365.25)
    out["target"] = do.shift(-horizon)
    out["date"] = record.index
    out["target_date"] = record.index + pd.Timedelta(days=horizon)
    return out.dropna(subset=["do_0", "target"]).reset_index(drop=True)


def latest(record: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The feature row for the most recent day with a reading: the row a live forecast is made from.

    The target lies in the future, so the row carries a placeholder target of NaN.
    Returns an empty frame if the record has no readings.
    """
    last = record["do_min"].last_valid_index()
    if last is None:
        return pd.DataFrame()
    known = record.loc[:last]
    padded = known.reindex(pd.date_range(known.index.min(), last + pd.Timedelta(days=horizon), freq="D"))
    padded.loc[padded.index[-1], "do_min"] = 0.0                 # so the row survives; removed below
    row = build(padded, horizon)
    row = row[row["date"] == last].copy()
    row["target"] = np.nan
    return row


FEATURES = ["do_0", "do_lag1", "do_lag2", "do_lag3", "do_lag6", "do_mean7", "do_min7", "do_mean30",
            "do_std30", "do_change1", "do_change3", "temp_0", "temp_change1", "temp_change3",
            "temp_mean7", "saturation", "deficit", "deficit_mean7", "flow_0", "flow_change1",
            "flow_change3", "flow_vs_30", "season_sin", "season_cos"]

GROUPS = {
    "recent oxygen": [f for f in FEATURES if f.startswith("do_")],
    "temperature and saturation": ["temp_0", "temp_change1", "temp_change3", "temp_mean7", "saturation",
                                   "deficit", "deficit_mean7"],
    "streamflow": [f for f in FEATURES if f.startswith("flow_")],
    "season": ["season_sin", "season_cos"],
}


def build_many(records: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """Examples from many sites, with a ``site`` column."""
    parts = []
    for site, record in records.items():
        table = build(record, horizon)
        if len(table):
            parts.append(table.assign(site=site))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FEATURES + ["target", "site"])
