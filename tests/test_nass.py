"""USDA NASS planted area: one series per estimate, withheld values dropped.

No network. The rows are invented.
"""

import json

import pandas as pd

from nsqueeze.io.sources.nass import period_code, to_canonical


def row(commodity, year, period, value, load="2026-03-31 12:00:00.000"):
    return {
        "commodity_desc": commodity,
        "short_desc": f"{commodity} - ACRES PLANTED",
        "year": str(year),
        "reference_period_desc": period,
        "Value": value,
        "load_time": load,
    }


def test_period_codes():
    assert period_code("YEAR") == "YEAR"
    assert period_code("YEAR - MAR ACREAGE") == "MAR"
    assert period_code("YEAR - JUN ACREAGE") == "JUN"
    assert period_code("YEAR - AUG FORECAST") == "AUG"


def test_rows_to_canonical():
    rows = [
        row("CORN", 2026, "YEAR - MAR ACREAGE", "90,000,000"),
        row("CORN", 2026, "YEAR", "91,500,000", "2026-11-10 12:00:00.000"),
        row("SOYBEANS", 2026, "YEAR - JUN ACREAGE", "85,000,000"),
        row("SOYBEANS", 2025, "YEAR", "(D)"),  # withheld
        {**row("CORN", 2026, "YEAR", "1"), "short_desc": "CORN, GRAIN - ACRES HARVESTED"},
    ]
    f = to_canonical(rows)
    assert list(f.series_id) == [
        "NASS.CORN.PLANTED.US.MAR",
        "NASS.CORN.PLANTED.US.YEAR",
        "NASS.SOYBEANS.PLANTED.US.JUN",
    ]
    assert f.value.tolist() == [90e6, 91.5e6, 85e6]
    assert (f.observed_at == pd.Timestamp(2026, 1, 1)).all() and (f.unit == "acres").all()
    assert json.loads(f.meta[1])["load_time"].startswith("2026-11-10")


def test_no_rows_gives_canonical_empty_frame():
    assert list(to_canonical([]).columns) == ["series_id", "observed_at", "value", "unit", "meta"]
