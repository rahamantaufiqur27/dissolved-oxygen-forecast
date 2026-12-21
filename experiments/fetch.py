"""Download the site records used by run_all.py.

Safe to re-run: cached sites are skipped. The USGS API has an hourly request
allowance for callers without a key. When it is used up the download carries
on through the older NWIS service, which is slower (about a minute a site).
"""

from __future__ import annotations

import sys
from pathlib import Path

from doforecast import data

CACHE = Path(__file__).resolve().parents[1] / "data"
MAX_SITES = 109

if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "auto"
    table = data.long_records(data.catalog(CACHE))
    chosen = table.head(MAX_SITES)
    print(len(table), "long-running stream sites; fetching the", len(chosen), "longest records", flush=True)
    outcome = data.download(chosen["site"], CACHE, workers=4, source=source)
    print(outcome["cached"], "sites cached")
    if outcome["retry_after"] is not None:
        print(f"Rate limit reached. Run this again in about {outcome['retry_after'] // 60 + 1} minutes.")
