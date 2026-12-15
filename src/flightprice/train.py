"""Train, tune and evaluate the model.   Run:  python -m flightprice.train

Evaluation is done on flights the model has never seen. The same flight number
repeats across dates at similar prices, so a plain random split lets the model
memorise a flight and look better than it is. Both scores are reported.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .data import ROOT, load_fares
from .features import INPUT_COLUMNS, preprocessing

SEED = 42
PARAM_SPACE = {
    "regressor__model__max_depth": [5, 6, 7, 8, 10],
    "regressor__model__learning_rate": [0.03, 0.05, 0.08, 0.12],
    "regressor__model__min_child_weight": [1, 5, 10, 20],
    "regressor__model__subsample": [0.7, 0.85, 1.0],
    "regressor__model__colsample_bytree": [0.5, 0.7, 0.9],
    "regressor__model__reg_lambda": [1, 5, 10],
}


def make_model(estimator) -> TransformedTargetRegressor:
    """Fit on log(price): an error of Rs 500 matters more on a Rs 4,000 fare than on Rs 60,000."""
    pipe = Pipeline([("prep", preprocessing()), ("model", estimator)])
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1)


def xgb(**params) -> XGBRegressor:
    base = dict(n_estimators=400, learning_rate=0.08, max_depth=7, tree_method="hist", n_jobs=2, random_state=SEED)
    return XGBRegressor(**{**base, **params})


def score(y, pred) -> dict:
    return {
        "r2": round(float(r2_score(y, pred)), 4),
        "mae": round(float(mean_absolute_error(y, pred))),
        "rmse": round(float(root_mean_squared_error(y, pred))),
        "mape_pct": round(float(mean_absolute_percentage_error(y, pred) * 100), 1),
    }


def median_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """'What does this route usually cost in this cabin?' The bar any model has to clear."""
    keys = ["cabin", "source", "destination"]
    return test[keys].merge(train.groupby(keys)["price"].median().reset_index(), on=keys, how="left")["price"].to_numpy()


def main() -> None:
    t0 = time.time()
    fares = load_fares()
    print(f"{len(fares):,} fares, {fares['flight'].nunique():,} flights")

    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(fares, groups=fares["flight"]))
    train, test = fares.iloc[tr], fares.iloc[te]
    X_train, X_test = train[INPUT_COLUMNS], test[INPUT_COLUMNS]
    y_train, y_test = train["price"], test["price"]

    results = {"baseline_route_median": score(y_test, median_baseline(train, test))}
    results["ridge"] = score(y_test, make_model(Ridge()).fit(X_train, y_train).predict(X_test))
    results["xgboost_default"] = score(y_test, make_model(xgb()).fit(X_train, y_train).predict(X_test))

    # Tune on a sample, with flights kept whole inside each fold.
    sample = train.sample(80_000, random_state=SEED)
    search = RandomizedSearchCV(
        make_model(xgb()), PARAM_SPACE, n_iter=20, cv=GroupKFold(3),
        scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=1, verbose=1,
    ).fit(sample[INPUT_COLUMNS], sample["price"], groups=sample["flight"])
    best = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    print("best params:", best)

    model = make_model(xgb(n_estimators=600, **best)).fit(X_train, y_train)
    pred = model.predict(X_test)
    results["xgboost_tuned"] = score(y_test, pred)

    # Same model, judged with the easier random split, to show how much it flatters.
    rtr, rte = train_test_split(fares, test_size=0.2, random_state=SEED)
    leaky = make_model(xgb(n_estimators=600, **best)).fit(rtr[INPUT_COLUMNS], rtr["price"])
    results["xgboost_tuned_random_split"] = score(rte["price"], leaky.predict(rte[INPUT_COLUMNS]))

    by_cabin = {c: score(g["price"], pred[test["cabin"].to_numpy() == c]) for c, g in test.groupby("cabin")}
    ratio = pd.Series(y_test.to_numpy() / pred).groupby(test["cabin"].to_numpy())
    bands = {c: [round(float(g.quantile(0.1)), 3), round(float(g.quantile(0.9)), 3)] for c, g in ratio}

    encoder = model.regressor_.named_steps["prep"].named_steps["encode"]
    gain = pd.Series(model.regressor_.named_steps["model"].feature_importances_, encoder.get_feature_names_out())
    family = gain.groupby(lambda f: next((c for c in ("airline", "cabin", "route", "departure_slot", "arrival_slot") if f.startswith(c + "_")), f)).sum()

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "flight_price_model.joblib", compress=3)
    (ROOT / "models" / "metrics.json").write_text(json.dumps({
        "rows": len(fares), "flights": int(fares["flight"].nunique()),
        "test_rows": len(test), "test_flights": int(test["flight"].nunique()),
        "best_params": best, "results": results, "tuned_by_cabin": by_cabin,
        "price_band_10_90": bands,
        "importance": {k: round(float(v), 4) for k, v in family.sort_values(ascending=False).items()},
    }, indent=2) + "\n")
    test.assign(predicted=pred.round()).to_parquet(ROOT / "reports" / "test_predictions.parquet")
    print(json.dumps(results, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
