"""Reproduce every number and figure in the README.

    python experiments/fetch.py      # once: downloads the site records
    python experiments/run_all.py

Design
    Sites are split once, at random, into 80% "known" sites and 20% "unseen"
    sites. The model is trained on known sites through 2020, calibrated on
    known sites in 2021, and tested on 2022-2025 at both groups. The unseen
    sites never contribute a single row to training or calibration.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from doforecast import data, evaluate, features, models

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"
TRAIN_END, CALIBRATION_END = "2021-01-01", "2022-01-01"
MIN_DAYS = 1500
BLUE, GREY, RED, GREEN = "#1565c0", "#9e9e9e", "#c62828", "#2e7d32"


def load() -> dict[str, pd.DataFrame]:
    records = {}
    for path in sorted((CACHE / "sites").glob("*.csv")):
        record = pd.read_csv(path, index_col=0, parse_dates=True)
        if record["do_min"].notna().sum() >= MIN_DAYS:
            records[path.stem] = record
    return records


def score(table: pd.DataFrame, forecaster: models.Forecaster, damped: models.DampedAnomaly,
          climatology: models.Climatology) -> dict:
    truth = table["target"].to_numpy()
    ai, same = forecaster.predict(table), models.persistence(table)
    usual = climatology.at(table["site"], table["target_date"])
    lower, upper = forecaster.interval(table, 0.9)
    out = {
        "forecasts": int(len(table)), "sites": int(table["site"].nunique()),
        "mae_model": evaluate.mae(truth, ai), "mae_persistence": evaluate.mae(truth, same),
        "mae_damped": evaluate.mae(truth, damped.predict(table)),
        "skill_vs_persistence": evaluate.skill(truth, ai, same),
        "interval_coverage_90": evaluate.coverage(truth, lower, upper),
        "interval_half_width": forecaster.half_width(0.9),
        "low_oxygen_days": int((truth < features.LOW_OXYGEN).sum()),
        "alarm_model": evaluate.alarm_scores(truth, ai),
        "alarm_persistence": evaluate.alarm_scores(truth, same),
        "onset_model": evaluate.onset_recall(truth, same, forecaster.probability_low(table)),
        "onset_damped": evaluate.onset_recall(truth, same, -damped.predict(table)),
    }
    known = np.isfinite(usual)
    if known.any():
        out["mae_climatology"] = evaluate.mae(truth[known], usual[known])
        out["skill_vs_damped"] = evaluate.skill(truth, ai, damped.predict(table))
    by_site = table.assign(ai=np.abs(truth - ai), same=np.abs(truth - same)).groupby("site")[["ai", "same"]].mean()
    out["share_of_sites_where_model_wins"] = float((by_site["ai"] < by_site["same"]).mean())
    return out


def main() -> dict:
    records = load()
    sites = sorted(records)
    rng = np.random.default_rng(0)
    unseen = set(rng.choice(sites, size=max(1, len(sites) // 5), replace=False))
    result = {"sites": len(sites), "known_sites": len(sites) - len(unseen), "unseen_sites": len(unseen),
              "site_days": int(sum(r["do_min"].notna().sum() for r in records.values())),
              "share_of_days_below_5": float(np.mean(np.concatenate(
                  [r["do_min"].dropna().to_numpy() for r in records.values()]) < features.LOW_OXYGEN)),
              "horizons": {}}
    kept = {}
    for horizon in features.HORIZONS:
        table = features.build_many(records, horizon)
        seen = ~table["site"].isin(unseen)
        training = table[seen & (table["target_date"] < TRAIN_END)]
        calibration = table[seen & (table["date"] >= TRAIN_END) & (table["target_date"] < CALIBRATION_END)]
        future = table[table["date"] >= CALIBRATION_END]
        climatology = models.Climatology.fit(training)
        damped = models.DampedAnomaly.fit(training, climatology)
        forecaster = models.Forecaster(horizon).fit(training, calibration)
        known_test, unseen_test = future[~future["site"].isin(unseen)], future[future["site"].isin(unseen)]
        entry = {"training_rows": int(len(training)), "calibration_rows": int(len(calibration)),
                 "damping": damped.phi,
                 "known_sites": score(known_test, forecaster, damped, climatology),
                 "unseen_sites": score(unseen_test, forecaster, damped, climatology)}
        sample = known_test.sample(min(len(known_test), 40000), random_state=0)
        importance = {}
        base = evaluate.mae(sample["target"], forecaster.predict(sample))
        for group, columns in features.GROUPS.items():
            shuffled = sample.copy()
            order = np.random.default_rng(1).permutation(len(sample))
            shuffled[columns] = sample[columns].to_numpy()[order]
            importance[group] = evaluate.mae(sample["target"], forecaster.predict(shuffled)) - base
        entry["error_added_when_shuffled"] = importance
        result["horizons"][str(horizon)] = entry
        kept[horizon] = (forecaster, damped, known_test, unseen_test)

    figures = ROOT / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    horizons = list(features.HORIZONS)
    ax = axes[0]

    def removed(group: str, key: str) -> list[float]:
        return [100 * (1 - result["horizons"][str(h)][group][key] / result["horizons"][str(h)][group]["mae_persistence"])
                for h in horizons]

    ax.plot(horizons, removed("known_sites", "mae_model"), marker="o", color=BLUE, label="machine learning, known sites")
    ax.plot(horizons, removed("unseen_sites", "mae_model"), marker="o", color=GREEN,
            label="machine learning, sites never trained on")
    ax.plot(horizons, removed("known_sites", "mae_damped"), marker="o", color="#78909c",
            label="damped anomaly, known sites")
    ax.axhline(0, color=GREY, linestyle=":", label="persistence")
    ax.set_xticks(horizons)
    ax.set_xlabel("days ahead"), ax.set_ylabel("forecast error removed, relative to persistence (%)")
    ax.set_title("Forecast skill, 2022–2025")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for key, label, color in (("onset_model", "machine learning", BLUE), ("onset_damped", "damped anomaly", "#78909c")):
        ax.plot(horizons, [100 * result["horizons"][str(h)]["known_sites"][key]["recall"] for h in horizons],
                marker="o", color=color, label=label)
    ax.plot(horizons, [100 * result["horizons"][str(h)]["unseen_sites"]["onset_model"]["recall"] for h in horizons],
            marker="o", color=GREEN, label="machine learning, unseen sites")
    ax.axhline(5, color=GREY, linestyle=":", label="no skill")
    ax.set_xticks(horizons)
    ax.set_xlabel("days ahead"), ax.set_ylabel("new low-oxygen episodes caught (%)")
    ax.set_title("Early warning at a 5% false-alarm rate")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    forecaster, _, known_test, _ = kept[3]
    season = known_test[(known_test["target_date"] >= "2024-05-01") & (known_test["target_date"] < "2024-10-15")]
    crossing = season[(season["do_0"] >= features.LOW_OXYGEN) & (season["target"] < features.LOW_OXYGEN)]
    site = crossing["site"].value_counts().idxmax() if len(crossing) else season["site"].iloc[0]
    year = season[season["site"] == site].set_index("target_date")
    lower, upper = forecaster.interval(year, 0.9)
    shown = pd.DataFrame({"lower": lower, "upper": upper, "forecast": forecaster.predict(year),
                          "measured": year["target"].to_numpy()}, index=year.index)
    shown = shown.reindex(pd.date_range(shown.index.min(), shown.index.max(), freq="D"))   # gaps stay gaps
    ax.fill_between(shown.index, shown["lower"], shown["upper"], color=BLUE, alpha=0.18, label="90% interval")
    ax.plot(shown.index, shown["forecast"], color=BLUE, linewidth=1.3, label="forecast issued 3 days before")
    ax.plot(shown.index, shown["measured"], color="black", linewidth=1.0, label="measured")
    ax.axhline(features.LOW_OXYGEN, color=RED, linestyle="--", linewidth=1, label="5 mg/L")
    ax.set_ylabel("daily minimum dissolved oxygen (mg/L)")
    ax.set_title(f"{site}, May to October 2024")
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(figures / "forecast_skill.png", dpi=150)
    plt.close(fig)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
