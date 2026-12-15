import datetime as dt

import pandas as pd
import pytest

from flightprice.data import load_fares, parse_duration, parse_stops
from flightprice.features import engineer
from flightprice.predict import predict_price

TRIP = dict(airline="Vistara", cabin="Economy", source="Delhi", destination="Mumbai",
            departure_date=dt.date(2022, 3, 1), departure=dt.time(9, 0), duration_min=135, stops=0, days_left=19)


def test_stops_become_an_ordinal():
    raw = pd.Series(["non-stop ", "1-stop\n\t\t\tVia IDR", "2+-stop", "1-stop\n"])
    assert parse_stops(raw).tolist() == [0, 1, 2, 1]


def test_malformed_duration_is_rebuilt_from_clock_times():
    text = pd.Series(["02h 10m", "1.03h m", "1.03h m"])
    dep, arr = pd.Series([600, 600, 1430]), pd.Series([730, 663, 53])
    assert parse_duration(text, dep, arr).tolist() == [130, 63, 63]


def test_full_load_keeps_every_distinct_fare():
    fares = load_fares()
    assert len(fares) == 300_259            # 300,261 raw rows minus 2 exact duplicates
    assert fares["days_left"].between(1, 49).all()


def test_time_slots_cover_the_day():
    row = load_fares().head(24).assign(departure_hour=range(24), arrival_hour=range(24))
    slots = engineer(row)["departure_slot"]
    assert slots.notna().all() and slots.nunique() == 6


def test_prediction_is_sane():
    economy = predict_price(**TRIP)
    business = predict_price(**{**TRIP, "cabin": "Business"})
    last_minute = predict_price(**{**TRIP, "days_left": 1})
    assert economy["low"] < economy["price"] < economy["high"]
    assert business["price"] > 3 * economy["price"]
    assert last_minute["price"] > economy["price"]


@pytest.mark.parametrize("bad", [{"destination": "Delhi"}, {"days_left": 90}, {"cabin": "Business", "airline": "Indigo"}])
def test_inputs_the_model_cannot_know_are_refused(bad):
    with pytest.raises(ValueError):
        predict_price(**{**TRIP, **bad})
