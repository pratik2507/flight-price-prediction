"""Streamlit app.   Run:  streamlit run app.py"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from flightprice.predict import AIRLINES, CITIES, MAX_DAYS_LEFT, build_row, load_metrics, load_model, predict_price  # noqa: E402

st.set_page_config(page_title="Flight price prediction", page_icon="✈️", layout="centered")
st.title("Flight price prediction")
st.caption("Typical fare for a domestic flight in India, learned from 3 lakh fares for travel in Feb–Mar 2022. "
           "Prices are at 2022 levels, so treat this as a model demo and not a live quote.")

left, right = st.columns(2)
cabin = left.radio("Cabin", list(AIRLINES), horizontal=True)
airline = right.selectbox("Airline", AIRLINES[cabin], index=len(AIRLINES[cabin]) - 1)
source = left.selectbox("From", CITIES, index=CITIES.index("Delhi"))
destination = right.selectbox("To", [c for c in CITIES if c != source], index=4)
booking = left.date_input("Booking date", dt.date.today())
travel = right.date_input("Travel date", booking + dt.timedelta(days=15),
                          min_value=booking + dt.timedelta(days=1), max_value=booking + dt.timedelta(days=MAX_DAYS_LEFT))
departure = left.time_input("Departure time", dt.time(9, 0), step=900)
stops = right.selectbox("Stops", [0, 1, 2], format_func=lambda s: {0: "Non-stop", 1: "1 stop", 2: "2 or more"}[s])
duration = st.slider("Total duration (hours)", 1.0, 30.0, 2.25 if stops == 0 else 8.0, 0.25)

if st.button("Predict fare", type="primary", width="stretch"):
    details = dict(airline=airline, cabin=cabin, source=source, destination=destination, departure_date=travel,
                   departure=departure, duration_min=int(duration * 60), stops=stops, days_left=(travel - booking).days)
    result = predict_price(**details)
    st.metric("Predicted fare", f"₹{result['price']:,}")
    st.write(f"8 in 10 unseen {cabin.lower()} fares fell between **₹{result['low']:,}** and **₹{result['high']:,}** "
             "for a prediction like this.")

    days = range(1, MAX_DAYS_LEFT + 1)
    rows = pd.concat([build_row(**{**details, "days_left": d}) for d in days])
    st.subheader("If you booked earlier or later")
    st.line_chart(pd.DataFrame({"Days before departure": list(days), "Predicted fare (₹)": load_model().predict(rows)}),
                  x="Days before departure", y="Predicted fare (₹)")

with st.expander("How good is the model?"):
    m = load_metrics()
    st.write(f"Tested on {m['test_rows']:,} fares from {m['test_flights']} flights it never saw in training.")
    names = {"baseline_route_median": "Route median (baseline)", "ridge": "Ridge regression",
             "xgboost_default": "XGBoost, default", "xgboost_tuned": "XGBoost, tuned"}
    table = pd.DataFrame(m["results"]).T.loc[list(names)].rename(index=names)
    st.dataframe(table.rename(columns={"r2": "R²", "mae": "MAE (₹)", "rmse": "RMSE (₹)", "mape_pct": "MAPE (%)"}))
