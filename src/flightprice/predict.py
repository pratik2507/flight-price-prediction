"""Turn a few flight details into a predicted fare. Used by the app and the tests."""
from __future__ import annotations

import datetime as dt
import json
from functools import lru_cache

import joblib
import pandas as pd

from .data import ROOT
from .features import INPUT_COLUMNS

CITIES = ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
AIRLINES = {
    "Economy": ["AirAsia", "Air India", "GO FIRST", "Indigo", "SpiceJet", "StarAir", "Trujet", "Vistara"],
    "Business": ["Air India", "Vistara"],
}
MAX_DAYS_LEFT = 49  # the training data stops here


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(ROOT / "models" / "flight_price_model.joblib")


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    return json.loads((ROOT / "models" / "metrics.json").read_text())


def build_row(*, airline: str, cabin: str, source: str, destination: str, departure_date: dt.date,
              departure: dt.time, duration_min: int, stops: int, days_left: int) -> pd.DataFrame:
    if source == destination:
        raise ValueError("Source and destination must be different.")
    if airline not in AIRLINES[cabin]:
        raise ValueError(f"{airline} has no {cabin} fares in the training data.")
    if not 1 <= days_left <= MAX_DAYS_LEFT:
        raise ValueError(f"The model only knows fares booked 1 to {MAX_DAYS_LEFT} days ahead.")
    arrival = (departure.hour * 60 + departure.minute + duration_min) % (24 * 60)
    return pd.DataFrame([{
        "airline": airline, "cabin": cabin, "source": source, "destination": destination,
        "departure_date": pd.Timestamp(departure_date), "departure_hour": departure.hour,
        "arrival_hour": arrival // 60, "stops": stops, "duration_min": duration_min, "days_left": days_left,
    }])[INPUT_COLUMNS]


def predict_price(**details) -> dict:
    """Predicted fare plus the range that 8 in 10 unseen fares fell into."""
    price = float(load_model().predict(build_row(**details))[0])
    low, high = load_metrics()["price_band_10_90"][details["cabin"]]
    return {"price": round(price), "low": round(price * low), "high": round(price * high)}
