from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doforecast import data, evaluate, features, models


def synthetic_site(seed: int, years: int = 3, offset: float = 0.0) -> pd.DataFrame:
    """Oxygen that follows saturation minus a slowly wandering biological deficit."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2015-01-01", periods=365 * years, freq="D")
    day = index.day_of_year.to_numpy()
    weather = np.zeros(len(index))
    deficit = np.zeros(len(index))
    for i in range(1, len(index)):
        weather[i] = 0.85 * weather[i - 1] + rng.normal(0, 1.2)
        deficit[i] = 0.9 * deficit[i - 1] + rng.normal(0, 0.25)
    temp = 15 - 10 * np.cos(2 * np.pi * day / 365.25) + weather
    oxygen = features.oxygen_saturation(temp) - (2.0 + offset + 0.08 * temp + deficit)
    flow = np.exp(3 + 0.5 * np.sin(2 * np.pi * day / 365.25) + rng.normal(0, 0.2, len(index)))
    return pd.DataFrame({"do_min": oxygen.clip(0), "temp": temp, "flow": flow}, index=index)


@pytest.fixture(scope="module")
def tables():
    """Six sites, five years: three to train on, one to calibrate, one to test."""
    records = {f"S{i}": synthetic_site(i, years=5, offset=0.3 * i) for i in range(6)}
    table = features.build_many(records, horizon=3)
    return (table[table["date"] < "2018-01-01"],
            table[(table["date"] >= "2018-01-01") & (table["date"] < "2019-01-01")],
            table[table["date"] >= "2019-01-01"])


def test_oxygen_saturation_matches_published_values():
    # standard table values at one atmosphere, fresh water
    assert features.oxygen_saturation([0, 10, 20, 30]) == pytest.approx([14.62, 11.29, 9.09, 7.56], abs=0.01)


def test_features_use_only_the_past():
    record = synthetic_site(1, years=1)
    table = features.build(record, horizon=3).set_index("date")
    day = pd.Timestamp("2015-06-01")
    assert table.loc[day, "target"] == pytest.approx(record.loc[day + pd.Timedelta(days=3), "do_min"])
    assert table.loc[day, "target_date"] == day + pd.Timedelta(days=3)
    altered = record.copy()
    altered.loc[altered.index > day, ["do_min", "temp", "flow"]] += 5.0      # change the future only
    again = features.build(altered, horizon=3).set_index("date")
    assert again.loc[day, features.FEATURES].to_numpy(dtype=float) == pytest.approx(
        table.loc[day, features.FEATURES].to_numpy(dtype=float))
    with pytest.raises(ValueError):
        features.build(record, horizon=0)


def test_rows_need_today_and_the_target():
    record = synthetic_site(2, years=1)
    record.loc["2015-03-10", "do_min"] = np.nan
    dates = set(features.build(record, horizon=1)["date"])
    assert pd.Timestamp("2015-03-10") not in dates            # nothing to start from
    assert pd.Timestamp("2015-03-09") not in dates            # nothing to score against
    assert pd.Timestamp("2015-03-11") in dates
    assert set(sum(features.GROUPS.values(), [])) == set(features.FEATURES)


def test_climatology_and_unknown_sites(tables):
    training = tables[0]
    climatology = models.Climatology.fit(training)
    summer = climatology.at(["S0"], [pd.Timestamp("2019-07-15")])[0]
    winter = climatology.at(["S0"], [pd.Timestamp("2019-01-15")])[0]
    assert winter > summer + 2.0                               # cold water holds more oxygen
    assert np.isnan(climatology.at(["elsewhere"], [pd.Timestamp("2019-07-15")])[0])
    edge = climatology.at(["S0", "S0"], [pd.Timestamp("2019-12-31"), pd.Timestamp("2020-01-01")])
    assert abs(edge[0] - edge[1]) < 0.3                        # no jump across the new year


def test_damped_anomaly_shrinks_and_falls_back(tables):
    training, _, test = tables
    damped = models.DampedAnomaly.fit(training, models.Climatology.fit(training))
    assert 0.3 < damped.phi < 1.0
    assert evaluate.mae(test["target"], damped.predict(test)) < evaluate.mae(test["target"], models.persistence(test))
    stranger = test.head(50).assign(site="elsewhere")
    assert damped.predict(stranger) == pytest.approx(stranger["do_0"].to_numpy())


def test_model_beats_persistence_and_reports_honest_intervals(tables):
    training, calibration, test = tables
    forecaster = models.Forecaster(horizon=3).fit(training, calibration, max_iter=120, min_samples_leaf=20)
    assert evaluate.skill(test["target"], forecaster.predict(test), models.persistence(test)) > 0.03
    lower, upper = forecaster.interval(test, coverage=0.9)
    assert evaluate.coverage(test["target"], lower, upper) == pytest.approx(0.9, abs=0.05)
    assert forecaster.half_width(0.5) < forecaster.half_width(0.9)
    assert (lower >= 0).all()


def test_probability_of_low_oxygen_behaves(tables):
    training, calibration, test = tables
    forecaster = models.Forecaster(horizon=3).fit(training, calibration, max_iter=60, min_samples_leaf=20)
    probability = forecaster.probability_low(test, threshold=5.0)
    assert ((probability >= 0) & (probability <= 1)).all()
    prediction = forecaster.predict(test)
    order = np.argsort(prediction)
    assert (np.diff(probability[order]) <= 1e-12).all()        # lower forecast, higher chance
    assert probability[prediction < 5.0].min() >= 0.5 if (prediction < 5.0).any() else True
    with pytest.raises(ValueError):
        models.Forecaster(horizon=3).fit(training, max_iter=5, min_samples_leaf=20).half_width()


def test_scores_by_hand():
    truth = [4.0, 6.0, 4.5, 7.0]
    assert evaluate.mae(truth, [5.0, 6.0, 4.5, 5.0]) == pytest.approx(0.75)
    assert evaluate.skill(truth, truth, [5, 5, 5, 5]) == pytest.approx(1.0)
    assert evaluate.skill(truth, [5, 5, 5, 5], [5, 5, 5, 5]) == pytest.approx(0.0)
    scores = evaluate.alarm_scores(truth, [4.8, 4.9, 5.5, 8.0])
    assert (scores["events"], scores["alarms"], scores["hits"]) == (2, 2, 1)
    assert scores["recall"] == pytest.approx(0.5) and scores["precision"] == pytest.approx(0.5)
    assert evaluate.coverage(truth, [3, 3, 5, 3], [5, 5, 6, 8]) == pytest.approx(0.5)


def test_onset_recall_ignores_days_already_low():
    today = np.array([6.0] * 100 + [6.0] * 4 + [3.0] * 5)
    truth = np.array([6.5] * 100 + [4.0] * 4 + [3.0] * 5)        # four onsets, five continuing episodes
    score = np.r_[np.linspace(0, 1, 100), [2.0, 2.0, 0.5, 2.0], [9.0] * 5]
    result = evaluate.onset_recall(truth, today, score, false_alarm_rate=0.05)
    assert result["onsets"] == 4
    assert result["recall"] == pytest.approx(0.75)
    assert result["alarms_per_onset_caught"] == pytest.approx((3 + 5) / 3)
    assert np.isnan(evaluate.onset_recall([6, 6], [6, 6], [0, 1])["recall"])


def test_catalog_and_value_parsing():
    payload = {"features": [
        {"properties": {"monitoring_location_id": "USGS-01234567", "state_name": "Ohio",
                        "begin": "2005-01-01T00:00:00", "end": "2026-01-01T00:00:00"}},
        {"properties": {"monitoring_location_id": "USGS-01234567", "state_name": "Ohio",
                        "begin": "2020-01-01T00:00:00", "end": "2021-01-01T00:00:00"}},
        {"properties": {"monitoring_location_id": "USGS-453604122060000", "state_name": "Washington",
                        "begin": "2000-01-01T00:00:00", "end": "2026-01-01T00:00:00"}},
        {"properties": {"monitoring_location_id": "USGS-07654321", "state_name": "Texas",
                        "begin": "2000-01-01T00:00:00", "end": "2015-01-01T00:00:00"}}]}
    table = data.parse_catalog(payload)
    assert len(table) == 3 and table["site"].is_unique
    assert list(data.long_records(table)["site"]) == ["USGS-01234567"]        # lake ID and ended record dropped
    assert len(data.long_records(table, stream_gauges_only=False)) == 2

    page = {"features": [{"properties": {"time_series_id": "a", "time": "2020-01-02", "value": "7.1"}},
                         {"properties": {"time_series_id": "a", "time": "2020-01-01", "value": "7.4"}},
                         {"properties": {"time_series_id": "b", "time": "2020-01-01", "value": "2.0"}}],
            "links": [{"rel": "next", "href": "https://example.org/next"}]}
    series, following = data.parse_values(page)
    assert series.tolist() == [7.4, 7.1] and following == "https://example.org/next"
    assert data.parse_values({"features": [], "links": []})[1] is None


def test_clean_removes_impossible_readings():
    frame = pd.DataFrame({"do_min": [8.0, -1.0, 40.0], "temp": [20.0, 99.0, 10.0], "flow": [5.0, -3.0, 0.0]})
    cleaned = data.clean(frame)
    assert cleaned["do_min"].isna().tolist() == [False, True, True]
    assert cleaned["temp"].isna().tolist() == [False, True, False]
    assert cleaned["flow"].isna().tolist() == [False, True, False]


def test_download_stops_at_the_rate_limit(monkeypatch, tmp_path):
    calls = []

    def fake_record(site, cache_dir="data", **kwargs):
        calls.append(site)
        if len(calls) >= 3:
            raise data.RateLimited(600)

    monkeypatch.setattr(data, "site_record", fake_record)
    outcome = data.download([f"USGS-{i:08d}" for i in range(50)], tmp_path, workers=1)
    assert outcome == {"cached": 2, "retry_after": 600}
    assert len(calls) == 3                                   # nothing requested after the limit
    assert "11 minutes" in str(data.RateLimited(600))


def test_latest_row_matches_the_row_built_once_the_future_is_known():
    record = synthetic_site(4, years=1)
    cut = pd.Timestamp("2015-08-20")
    live = features.latest(record.loc[:cut], horizon=3)
    assert len(live) == 1 and live["date"].iloc[0] == cut and np.isnan(live["target"].iloc[0])
    later = features.build(record, horizon=3).set_index("date").loc[cut]
    assert live[features.FEATURES].iloc[0].to_numpy(dtype=float) == pytest.approx(
        later[features.FEATURES].to_numpy(dtype=float))
    stale = record.loc[:cut].copy()
    stale.loc["2015-08-18":, "do_min"] = np.nan                  # sensor silent for the last three days
    assert features.latest(stale, horizon=1)["date"].iloc[0] == pd.Timestamp("2015-08-17")
    assert features.latest(record.assign(do_min=np.nan), horizon=1).empty


def test_legacy_response_parsing_and_fallback(monkeypatch, tmp_path):
    def series(parameter, statistic, values):
        return {"variable": {"variableCode": [{"value": parameter}], "noDataValue": -999999.0,
                             "options": {"option": [{"optionCode": statistic}]}},
                "values": [{"value": [{"value": str(v), "dateTime": f"2020-01-{d:02d}T00:00:00.000"}
                                      for d, v in enumerate(values, start=1)]}]}
    payload = {"value": {"timeSeries": [series("00300", "00002", [7.1, -999999, 6.8]),
                                        series("00300", "00003", [9.0, 9.1, 9.2]),       # daily mean: not wanted
                                        series("00010", "00003", [12.0, 12.5, 13.0]),
                                        series("00060", "00003", [40, 42, 39])]}}
    found = data.parse_legacy(payload)
    assert set(found) == {"do_min", "temp", "flow"}
    assert found["do_min"].tolist() == [7.1, 6.8] and found["temp"].tolist() == [12.0, 12.5, 13.0]
    assert data.year_blocks("2008-01-01", "2025-12-31") == [
        ("2008-01-01", "2013-12-31"), ("2014-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31")]

    def limited(*args, **kwargs):
        raise data.RateLimited(900)

    monkeypatch.setattr(data, "fetch_series", limited)
    monkeypatch.setattr(data, "fetch_legacy", lambda site, start, end: found)
    with pytest.raises(data.RateLimited):
        data.site_record("USGS-00000001", cache_dir=tmp_path, source="api")
    record = data.site_record("USGS-00000001", cache_dir=tmp_path)            # auto: falls back
    assert list(record.columns) == ["do_min", "temp", "flow"] and len(record) == 3
    assert np.isnan(record.loc["2020-01-02", "do_min"]) and record.loc["2020-01-03", "flow"] == 39
