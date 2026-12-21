"""Command line interface.

    doforecast train                      # fit models on the cached site records
    doforecast forecast USGS-02336300     # latest readings -> 1, 3 and 7 day outlook
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from . import data, features, models

TRAIN_END, CALIBRATION_END = "2021-01-01", "2022-01-01"


def train(cache: str, out: str) -> int:
    records = {}
    for path in sorted((Path(cache) / "sites").glob("*.csv")):
        record = pd.read_csv(path, index_col=0, parse_dates=True)
        if record["do_min"].notna().sum() >= 1500:
            records[path.stem] = record
    if not records:
        print("No site records found. Run experiments/fetch.py first.")
        return 1
    fitted = {}
    for horizon in features.HORIZONS:
        table = features.build_many(records, horizon)
        training = table[table["target_date"] < TRAIN_END]
        calibration = table[(table["date"] >= TRAIN_END) & (table["target_date"] < CALIBRATION_END)]
        fitted[horizon] = models.Forecaster(horizon).fit(training, calibration)
        print(f"{horizon}-day model: {len(training):,} training rows from {training['site'].nunique()} sites")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, out)
    print("saved", out)
    return 0


def forecast(site: str, model_path: str, days: int = 60) -> int:
    if not Path(model_path).exists():
        print("No fitted models found. Run `doforecast train` first.")
        return 1
    fitted = joblib.load(model_path)
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=days)
    columns = {name: data.fetch_series(site, parameter, statistic, start.strftime("%Y-%m-%d"),
                                       end.strftime("%Y-%m-%d"))
               for name, (parameter, statistic) in data.SERIES.items()}
    record = pd.DataFrame(columns)
    if record.empty or record["do_min"].notna().sum() < 5:
        print(f"{site}: no recent daily-minimum dissolved oxygen.")
        return 1
    record = data.clean(record.reindex(pd.date_range(record.index.min(), record.index.max(), freq="D")))
    last = record["do_min"].last_valid_index()
    print(f"{site}: latest daily minimum {record.loc[last, 'do_min']:.1f} mg/L on {last.date()}")
    print(f"{'target date':>12} {'forecast':>9} {'90% interval':>14} {'chance below 5 mg/L':>20}")
    for horizon, forecaster in fitted.items():
        row = features.latest(record, horizon)
        if row.empty:
            continue
        lower, upper = forecaster.interval(row, 0.9)
        chance = forecaster.probability_low(row)[0]
        print(f"{str((last + pd.Timedelta(days=horizon)).date()):>12} {forecaster.predict(row)[0]:>8.1f}  "
              f"{lower[0]:>5.1f} to {upper[0]:<5.1f} {chance:>19.0%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="doforecast", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default="data")
    parser.add_argument("--models", default="models/forecasters.joblib")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    one = sub.add_parser("forecast")
    one.add_argument("site", help="USGS monitoring location, for example USGS-02336300")
    args = parser.parse_args(argv)
    if args.command == "train":
        return train(args.cache, args.models)
    return forecast(args.site, args.models)


if __name__ == "__main__":
    raise SystemExit(main())
