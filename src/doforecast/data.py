"""Daily sensor records from the U.S. Geological Survey water data API.

Three daily series are used at each site:

    dissolved oxygen, daily minimum   parameter 00300, statistic 00002   mg/L
    water temperature, daily mean     parameter 00010, statistic 00003   deg C
    streamflow, daily mean            parameter 00060, statistic 00003   cubic feet per second

The daily minimum is the value that matters for aquatic life: oxygen falls
overnight when plants and bacteria respire without photosynthesis to replace
it, and a stream with a healthy daily mean can still suffocate fish before
dawn.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
LEGACY = "https://waterservices.usgs.gov/nwis/dv/"
SERIES = {"do_min": ("00300", "00002"), "temp": ("00010", "00003"), "flow": ("00060", "00003")}


class RateLimited(RuntimeError):
    """The API's hourly request allowance is used up; ``retry_after`` is in seconds."""

    def __init__(self, retry_after: int):
        super().__init__(f"USGS API rate limit reached; retry in about {retry_after // 60 + 1} minutes")
        self.retry_after = retry_after


def _get(url: str, params: dict | None, retries: int = 5) -> dict:
    """GET with retries for dropped connections. A rate-limit response is not retried.

    Without an API key the service allows 1,000 requests an hour, and requests
    made while over the limit still count, so the only useful response is to stop.
    """
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=120,
                                headers={"User-Agent": "doforecast/0.1 (research)"})
            if resp.status_code == 429:
                raise RateLimited(int(resp.headers.get("Retry-After", 3600)))
            resp.raise_for_status()
            return resp.json()
        except RateLimited:
            raise
        except (requests.RequestException, ValueError) as exc:
            last = exc
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"USGS request failed: {last}")


def parse_catalog(payload: dict) -> pd.DataFrame:
    """Daily-minimum dissolved-oxygen series listed by the metadata endpoint."""
    rows = [f["properties"] for f in payload.get("features", [])]
    columns = ["site", "state", "begin", "end", "years"]
    if not rows:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(rows)
    begin = pd.to_datetime(table["begin"], errors="coerce")
    end = pd.to_datetime(table["end"], errors="coerce")
    out = pd.DataFrame({"site": table["monitoring_location_id"], "state": table["state_name"],
                        "begin": begin, "end": end, "years": (end - begin).dt.days / 365.25})
    out = out.dropna(subset=["begin", "end"])
    return out.sort_values("years", ascending=False).drop_duplicates("site").reset_index(drop=True)


def catalog(cache_dir: str | Path = "data") -> pd.DataFrame:
    """Every site with a daily-minimum dissolved-oxygen record, cached."""
    path = Path(cache_dir) / "catalog.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["begin", "end"])
    payload = _get(f"{API}/time-series-metadata/items",
                   {"parameter_code": "00300", "statistic_id": "00002", "limit": 10000, "f": "json",
                    "skipGeometry": "true"})
    table = parse_catalog(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def long_records(table: pd.DataFrame, min_years: float = 8.0, active_since: str = "2024-01-01",
                 stream_gauges_only: bool = True) -> pd.DataFrame:
    """Sites with a long record that is still running.

    Stream gauges carry 8- to 10-digit station numbers; 15-digit numbers are
    latitude-longitude identifiers used for lakes, estuaries and wells.
    """
    keep = (table["years"] >= min_years) & (table["end"] >= pd.Timestamp(active_since))
    if stream_gauges_only:
        keep &= table["site"].str.replace("USGS-", "", regex=False).str.len() <= 10
    return table[keep].reset_index(drop=True)


def parse_values(payload: dict) -> tuple[pd.Series, str | None]:
    """One page of daily values (longest sensor if several) and the next page's URL."""
    rows = [(f["properties"].get("time_series_id"), f["properties"].get("time"), f["properties"].get("value"))
            for f in payload.get("features", [])]
    following = next((link["href"] for link in payload.get("links", []) if link.get("rel") == "next"), None)
    if not rows:
        return pd.Series(dtype=float), following
    frame = pd.DataFrame(rows, columns=["sensor", "time", "value"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna()
    if frame.empty:
        return pd.Series(dtype=float), following
    sensor = frame["sensor"].value_counts().idxmax()
    frame = frame[frame["sensor"] == sensor]
    series = pd.Series(frame["value"].to_numpy(), index=pd.to_datetime(frame["time"].str[:10]))
    return series[~series.index.duplicated()].sort_index(), following


def fetch_series(site: str, parameter: str, statistic: str, start: str, end: str) -> pd.Series:
    url = f"{API}/daily/items"
    params = {"monitoring_location_id": site, "parameter_code": parameter, "statistic_id": statistic,
              "time": f"{start}/{end}", "limit": 10000, "f": "json", "skipGeometry": "true",
              "properties": "time,value,time_series_id"}
    parts = []
    for _ in range(10):
        series, url = parse_values(_get(url, params))
        parts.append(series)
        params = None
        if not url:
            break
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.Series(dtype=float)
    joined = pd.concat(parts)
    return joined[~joined.index.duplicated()].sort_index()


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop physically impossible readings (sensor faults and placeholder values)."""
    out = frame.copy()
    out.loc[(out["do_min"] < 0) | (out["do_min"] > 25), "do_min"] = float("nan")
    out.loc[(out["temp"] < -1) | (out["temp"] > 45), "temp"] = float("nan")
    out.loc[out["flow"] < 0, "flow"] = float("nan")
    return out


def parse_legacy(payload: dict) -> dict[str, pd.Series]:
    """Daily series from the older NWIS service, keyed like ``SERIES`` (longest sensor if several)."""
    wanted = {codes: name for name, codes in SERIES.items()}
    found: dict[str, pd.Series] = {}
    for series in payload.get("value", {}).get("timeSeries", []):
        variable = series.get("variable", {})
        parameter = (variable.get("variableCode") or [{}])[0].get("value")
        statistic = ((variable.get("options") or {}).get("option") or [{}])[0].get("optionCode")
        name = wanted.get((parameter, statistic))
        if name is None:
            continue
        no_data = variable.get("noDataValue")
        for block in series.get("values", []):
            points = block.get("value", [])
            if not points:
                continue
            values = pd.to_numeric(pd.Series([p["value"] for p in points]), errors="coerce")
            candidate = pd.Series(values.to_numpy(), index=pd.to_datetime([p["dateTime"][:10] for p in points]))
            candidate = candidate[candidate != no_data].dropna()
            candidate = candidate[~candidate.index.duplicated()].sort_index()
            if len(candidate) > len(found.get(name, [])):
                found[name] = candidate
    return found


def year_blocks(start: str, end: str, years: int = 6) -> list[tuple[str, str]]:
    """Split a date range into consecutive blocks of at most ``years`` calendar years."""
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    blocks = []
    while first <= last:
        stop = min(pd.Timestamp(year=first.year + years - 1, month=12, day=31), last)
        blocks.append((first.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        first = stop + pd.Timedelta(days=1)
    return blocks


def fetch_legacy(site: str, start: str, end: str) -> dict[str, pd.Series]:
    """All three series from the older NWIS service, a few years per request.

    Slower than the API (tens of seconds a request) and it drops long
    responses, hence the short blocks, but it has no hourly allowance.
    """
    parameters = ",".join(sorted({codes[0] for codes in SERIES.values()}))
    statistics = ",".join(sorted({codes[1] for codes in SERIES.values()}))
    pieces: dict[str, list[pd.Series]] = {name: [] for name in SERIES}
    for block_start, block_end in year_blocks(start, end):
        payload = _get(LEGACY, {"format": "json", "sites": site.replace("USGS-", ""),
                                "parameterCd": parameters, "statCd": statistics,
                                "startDT": block_start, "endDT": block_end})
        for name, series in parse_legacy(payload).items():
            pieces[name].append(series)
    return {name: (pd.concat(parts).sort_index() if parts else pd.Series(dtype=float))
            for name, parts in pieces.items()}


def site_record(site: str, start: str = "2008-01-01", end: str = "2025-12-31",
                cache_dir: str | Path = "data", source: str = "auto") -> pd.DataFrame:
    """One site's daily table (do_min, temp, flow) on a continuous calendar, cached as CSV.

    ``source`` is "api", "legacy", or "auto": the API, falling back to the
    older service when the API's hourly allowance is used up. Both serve the
    same values.
    """
    path = Path(cache_dir) / "sites" / f"{site}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    if source == "legacy":
        columns = fetch_legacy(site, start, end)
    else:
        try:
            columns = {name: fetch_series(site, parameter, statistic, start, end)
                       for name, (parameter, statistic) in SERIES.items()}
        except RateLimited:
            if source == "api":
                raise
            columns = fetch_legacy(site, start, end)
    frame = pd.DataFrame({name: series[~series.index.duplicated()] for name, series in columns.items()})
    if len(frame):
        frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="D"))
    frame = clean(frame.reindex(columns=list(SERIES)))
    frame.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)
    return frame


def download(sites, cache_dir: str | Path = "data", workers: int = 3, **kwargs) -> dict:
    """Fetch many sites a few at a time, stopping cleanly if the rate limit is reached.

    Returns how many sites are cached and, if the limit was hit, how long to wait.
    Cached sites are skipped, so calling this again later resumes the job.
    """
    state = {"retry_after": None}

    def one(site):
        if state["retry_after"] is not None:
            return 0
        try:
            site_record(site, cache_dir=cache_dir, **kwargs)
            return 1
        except RateLimited as limit:
            state["retry_after"] = limit.retry_after
            return 0
        except Exception:
            return 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cached = sum(pool.map(one, list(sites)))
    return {"cached": cached, "retry_after": state["retry_after"]}
