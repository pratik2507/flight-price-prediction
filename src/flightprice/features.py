"""Feature engineering and preprocessing.

The whole transformation lives inside one scikit-learn Pipeline, so training
and the Streamlit app run exactly the same code on a row of flight details.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

INPUT_COLUMNS = [
    "airline", "cabin", "source", "destination", "departure_date",
    "departure_hour", "arrival_hour", "stops", "duration_min", "days_left",
]

CATEGORICAL = ["airline", "cabin", "route", "departure_slot", "arrival_slot"]
NUMERIC = ["stops", "duration_hours", "days_left", "last_week", "departure_weekday"]

SLOTS = ["Night", "Early morning", "Morning", "Afternoon", "Evening", "Late evening"]


def time_slot(hour: pd.Series) -> pd.Series:
    """Six four-hour buckets: 00-04 Night, 04-08 Early morning, ... 20-24 Late evening."""
    return (hour // 4).map(dict(enumerate(SLOTS)))


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["airline"] = df["airline"]
    out["cabin"] = df["cabin"]
    out["route"] = df["source"] + " > " + df["destination"]
    out["departure_slot"] = time_slot(df["departure_hour"])
    out["arrival_slot"] = time_slot(df["arrival_hour"])
    out["stops"] = df["stops"].astype(int)
    out["duration_hours"] = df["duration_min"] / 60
    out["days_left"] = df["days_left"].astype(int)
    out["last_week"] = (df["days_left"] <= 7).astype(int)
    out["departure_weekday"] = pd.to_datetime(df["departure_date"]).dt.dayofweek
    return out


def preprocessing() -> Pipeline:
    encode = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="float32"), CATEGORICAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FunctionTransformer(engineer)), ("encode", encode)])
