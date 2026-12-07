"""USDA NASS Quick Stats: US planted area of corn and soybeans, every published estimate.

NASS publishes several estimates of the same year: the March intentions (Prospective
Plantings), the June Acreage report, the monthly crop forecasts and the final figure. Each
estimate is its own series, so the March and June values stay apart from the final one:
``NASS.CORN.PLANTED.US.MAR`` (March), ``.JUN``, ``.AUG`` ... and ``.YEAR`` (final). The value
is in acres. ``meta`` keeps the NASS load time, the time that the estimate was published or
last revised. Needs QUICK_STATS_KEY.
"""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from nsqueeze.io.sources.base import Source

URL = "https://quickstats.nass.usda.gov/api/api_GET/"
COMMODITIES = ("CORN", "SOYBEANS")
COLUMNS = ["series_id", "observed_at", "value", "unit", "meta"]


def period_code(reference_period: str) -> str:
    """'YEAR' -> 'YEAR'; 'YEAR - MAR ACREAGE' -> 'MAR'; 'YEAR - AUG FORECAST' -> 'AUG'."""
    parts = reference_period.split(" - ")
    return "YEAR" if len(parts) == 1 else parts[1].split()[0]


def to_canonical(rows: list[dict]) -> pd.DataFrame:
    """Quick Stats JSON rows -> one row per commodity, year and estimate."""
    out = [
        {
            "series_id": f"NASS.{r['commodity_desc']}.PLANTED.US."
            + period_code(r["reference_period_desc"]),
            "observed_at": pd.Timestamp(int(r["year"]), 1, 1),
            "value": float(str(r["Value"]).replace(",", "")),
            "unit": "acres",
            "meta": json.dumps(
                {"reference_period": r["reference_period_desc"], "load_time": r["load_time"]}
            ),
        }
        for r in rows
        if r.get("short_desc") == f"{r['commodity_desc']} - ACRES PLANTED"
        and str(r["Value"]).replace(",", "").strip().isdigit()  # "(D)" marks a withheld value
    ]
    return pd.DataFrame(out, columns=COLUMNS)


class NASSPlanted(Source):
    name = "usda_nass"
    env_key = "QUICK_STATS_KEY"
    verified = True  # corn and soybean rows fetched and parsed on 2026-12-07

    def fetch(self, start: dt.date, end: dt.date) -> pd.DataFrame:
        rows = []
        for c in COMMODITIES:
            r = self.client.get(
                URL,
                params={
                    "key": self.api_key,
                    "source_desc": "SURVEY",
                    "sector_desc": "CROPS",
                    "commodity_desc": c,
                    "statisticcat_desc": "AREA PLANTED",
                    "agg_level_desc": "NATIONAL",
                    "freq_desc": "ANNUAL",
                    "unit_desc": "ACRES",
                    "year__GE": start.year,
                    "year__LE": end.year,
                    "format": "JSON",
                },
            )
            if r.status_code == 400 and "no data" in r.text.lower():
                continue  # Quick Stats answers 400 when a query matches nothing
            r.raise_for_status()
            self.keep_raw(r.content, "json")
            rows += r.json()["data"]
        return to_canonical(rows)
