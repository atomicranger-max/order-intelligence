"""Feature engineering shared by training and serving (Part B Stage 1, task 2)."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
TARGET = "delivery_time_min"
DIST_BINS = (3.0, 6.0)  # short < 3 km, medium 3-6 km, long > 6 km (fixed, not learned from data)

NUM_COLS = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "rating",
            "avg_prep_min", "price_tier", "hour", "hour_sin", "hour_cos", "peak", "rest_freq",
            "dist_x_rain"]
CAT_COLS = ["city", "weather", "payment_mode", "cuisine", "dist_band"]

_REST_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "restaurants.csv")


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(_REST_PATH).set_index("restaurant_id")


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Raw order rows -> model features. Only columns known at order time are used.
    freq_counts = {restaurant_id: number of TRAINING orders}; unseen ids get 0."""
    rest = _restaurants()
    out = pd.DataFrame(index=df.index)

    ts = pd.to_datetime(df["order_ts"])
    hour = ts.dt.hour
    out["hour"] = hour.astype(float)
    out["peak"] = ((hour >= 19) & (hour <= 21)).astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    rid = df["restaurant_id"]
    out["rating"] = rid.map(rest["rating"]).astype(float)
    out["avg_prep_min"] = rid.map(rest["avg_prep_min"]).astype(float)
    out["price_tier"] = rid.map(rest["price_tier"]).astype(float)
    out["cuisine"] = rid.map(rest["cuisine"]).astype(object)
    out["rest_freq"] = rid.map(freq_counts).fillna(0).astype(float)

    for c in ["items", "order_value_inr", "distance_km", "rider_load", "promo_used"]:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    for c in ["city", "weather", "payment_mode"]:
        s = df[c].astype(object)
        out[c] = s.where(s.notna(), np.nan)

    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = out["distance_km"] * rain            # interaction (NaN stays NaN)

    d = out["distance_km"]
    band = np.select([d.isna(), d < DIST_BINS[0], d <= DIST_BINS[1]], ["unknown", "short", "medium"],
                     default="long")
    out["dist_band"] = pd.Series(band, index=df.index, dtype=object)  # binned feature
    return out[NUM_COLS + CAT_COLS]


def make_preprocessor(linear: bool) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first" if linear else None,
                                             handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)], sparse_threshold=0)


def make_pipe(model, freq_counts: dict, linear: bool) -> Pipeline:
    """build_features is ALWAYS the first step, so training and serving share one code path."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_validation_split(train: pd.DataFrame):
    """The ONE ETA validation split (80/20, seed 42) reused everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=SEED)