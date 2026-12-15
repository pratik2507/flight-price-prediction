"""Load and clean the raw EaseMyTrip fare files.

The raw CSVs are kept untouched in data/raw. Everything that happens to them
is in this file, so a cleaning mistake can be fixed and re-run from source.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# Days left = travel date minus this date. It reproduces the days_left column of the published dataset.
BOOKING_DATE = pd.Timestamp("2022-02-10")


def parse_stops(text: pd.Series) -> pd.Series:
    """'non-stop ' -> 0, '1-stop Via IDR' -> 1, '2+-stop' -> 2 (an ordinal count)."""
    t = text.str.strip().str.lower()
    stops = pd.Series(pd.NA, index=text.index, dtype="Int64")
    stops[t.str.startswith("non-stop")] = 0
    stops[t.str.startswith("1-stop")] = 1
    stops[t.str.startswith("2+-stop")] = 2
    return stops


def minutes_of_day(hhmm: pd.Series) -> pd.Series:
    parts = hhmm.str.strip().str.split(":", expand=True).astype(int)
    return parts[0] * 60 + parts[1]


def parse_duration(text: pd.Series, dep_min: pd.Series, arr_min: pd.Series) -> pd.Series:
    """'02h 10m' -> 130 minutes.

    A handful of rows are malformed ('1.03h m'). For those the duration is
    rebuilt from the departure and arrival clock times instead of guessing
    whether '.03' means minutes or a fraction of an hour.
    """
    parts = text.str.extract(r"^(\d+)h (\d+)m$").astype(float)
    parsed = parts[0] * 60 + parts[1]
    from_clock = (arr_min - dep_min) % (24 * 60)
    return parsed.fillna(from_clock).astype(int)


def clean(raw: pd.DataFrame, cabin: str) -> pd.DataFrame:
    dep, arr = minutes_of_day(raw["dep_time"]), minutes_of_day(raw["arr_time"])
    date = pd.to_datetime(raw["date"], format="%d-%m-%Y")
    return pd.DataFrame(
        {
            "flight": raw["ch_code"].str.strip() + "-" + raw["num_code"].astype(str),
            "airline": raw["airline"].str.strip(),
            "cabin": cabin,
            "source": raw["from"].str.strip(),
            "destination": raw["to"].str.strip(),
            "departure_date": date,
            "departure_hour": dep // 60,
            "arrival_hour": arr // 60,
            "stops": parse_stops(raw["stop"]),
            "duration_min": parse_duration(raw["time_taken"], dep, arr),
            "days_left": (date - BOOKING_DATE).dt.days,
            "price": raw["price"].str.replace(",", "", regex=False).astype(int),
        }
    )


def load_fares(raw_dir: Path = RAW) -> pd.DataFrame:
    """Return one tidy row per fare, with integrity checks that stop a bad load."""
    frames = []
    for cabin in ("Economy", "Business"):
        raw = pd.read_csv(raw_dir / f"{cabin.lower()}.csv.gz", encoding="utf-8-sig")
        tidy = clean(raw, cabin)
        assert len(tidy) == len(raw), "cleaning must not add or drop rows"
        frames.append(tidy)
    fares = pd.concat(frames, ignore_index=True)

    assert not fares.isna().any().any(), "unparsed values left in the table"
    assert (fares["source"] != fares["destination"]).all()
    assert fares["price"].gt(0).all() and fares["duration_min"].gt(0).all()
    return fares.drop_duplicates(ignore_index=True)
