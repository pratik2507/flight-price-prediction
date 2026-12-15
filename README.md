# Flight price prediction

Predicts what a domestic flight in India typically costs, from the airline, route, cabin, timing and how early you book. A tuned XGBoost model trained on 3 lakh real fares, served through a Streamlit app.

![The app](reports/figures/app.png)

## Results

Tested on 53,633 fares from 314 flights that were kept out of training.

| Model | MAE | MAPE | R² |
|---|---|---|---|
| Route median (baseline) | ₹4,626 | 39.3% | 0.864 |
| Ridge regression | ₹4,351 | 26.7% | 0.865 |
| XGBoost, default | ₹2,648 | 15.8% | 0.945 |
| **XGBoost, tuned** | **₹2,595** | **15.8%** | **0.949** |

By cabin, the tuned model is off by ₹1,125 on an average economy fare and ₹6,415 on business.

**Read the R² with care.** Business fares are about eight times economy fares, so knowing the cabin alone explains most of the variance. Inside one cabin the R² is 0.71 (economy) and 0.59 (business). That is the fairer picture.

![Model comparison](reports/figures/model_comparison.png)

## What the data shows

![Booking window](reports/figures/booking_window.png)

## Why the test split matters

The same flight number repeats across dates at similar prices. With an ordinary random split, the model sees almost the same row in training and in testing.

| Split | MAE | R² |
|---|---|---|
| Random rows | ₹1,951 | 0.975 |
| **Whole flights held out (used here)** | **₹2,595** | **0.949** |

The random split looks 25% better and means less, so every number above uses the harder test.

## How it works

```
data/raw/*.csv.gz  ->  data.py      parse text, rebuild malformed durations, check row counts
                   ->  features.py  route, time slots, ordinal stops, last-week flag, weekday
                   ->  train.py     baseline, Ridge, XGBoost, tuning with flights kept whole per fold
                   ->  models/      one pipeline file: preprocessing + model
                   ->  app.py       loads that file, so training and serving share the same code
```

The model learns log(price). An error of ₹500 matters more on a ₹4,000 ticket than on a ₹60,000 one.

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py                         # the app, using the trained model in models/

PYTHONPATH=src python -m flightprice.train   # retrain (about 3 minutes on 2 cores)
python scripts/figures.py                    # redraw the charts
pytest                                       # 10 tests
```

## Limits

- Fares are for travel between 11 Feb and 31 Mar 2022. Prices today are different, and some of these airlines no longer fly.
- In this data, days left and travel date move together, so the model cannot separate "booked late" from "flew in February".
- It covers six cities and bookings 1 to 49 days ahead. The app refuses anything outside that.
- It predicts a typical fare, not the price you will be quoted.

## Data

[Flight Price Prediction](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) on Kaggle: fares from EaseMyTrip, collected by Shubham Bathwal. The raw files here come from a [CC0-licensed copy](https://github.com/jatin-mehra119/flight-price-prediction). Code is MIT licensed.
