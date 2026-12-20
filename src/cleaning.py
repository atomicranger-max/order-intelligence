import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
IMPUTE_NUM = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")
FMT_ISO = "%Y-%m-%d %H:%M"
FMT_DMY = "%d/%m/%Y %H:%M"


def load_raw(path: str = "data/orders.csv") -> pd.DataFrame:
    # keep the text "NA" as text until cleaning step 2; truly empty cells load as missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def parse_order_ts(s: pd.Series) -> pd.Series:
    """Parse each of the two formats with its own explicit format string."""
    s = s.astype(str).str.strip()
    dmy = s.str.contains("/", regex=False)
    iso_part = pd.to_datetime(s[~dmy], format=FMT_ISO)
    dmy_part = pd.to_datetime(s[dmy], format=FMT_DMY)
    return pd.concat([iso_part, dmy_part]).reindex(s.index)


def clean_orders(df: pd.DataFrame):
    """Apply cleaning steps 1-4 in order. Returns (cleaned_df, log_df)."""
    log = [("raw file", len(df), missing_cells(df))]

    # step 1: exact duplicates
    out = df.drop_duplicates(keep="first").copy()
    log.append(("cleaning step 1: remove exact duplicates", len(out), missing_cells(out)))

    # step 2: standardise strings
    for col in ["city", "weather", "payment_mode"]:
        out[col] = out[col].str.strip()
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace("NA", np.nan)
    log.append(("cleaning step 2: standardise strings (text NA -> missing)", len(out), missing_cells(out)))

    # step 3: types
    val = out["order_value_inr"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    out["order_value_inr"] = pd.to_numeric(val).astype(float)
    out["order_ts"] = parse_order_ts(out["order_ts"])
    log.append(("cleaning step 3: correct types (value, timestamp)", len(out), missing_cells(out)))

    # step 4: impossible values (extreme baskets are NOT touched: Part C needs them)
    bad = (out["items"] == 0) | (out["distance_km"] < 0)
    out = out[~bad].reset_index(drop=True)
    log.append(("cleaning step 4: remove impossible values", len(out), missing_cells(out)))

    return out, pd.DataFrame(log, columns=["Step", "Rows", "Missing cells"])


def assert_clean(df: pd.DataFrame) -> None:
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed timestamp"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "timestamp outside the stated window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    print("All cleaning assertions passed.")


def defect_counts(raw: pd.DataFrame) -> dict:
    """Counts for the data-quality table, measured on the raw file after removing duplicates."""
    d = raw.drop_duplicates()
    ts = parse_order_ts(d["order_ts"])
    return {
        "duplicates": len(raw) - len(d),
        "items_zero": int((d["items"] == 0).sum()),
        "dist_negative": int((d["distance_km"] < 0).sum()),
        "impossible_rows": int(((d["items"] == 0) | (d["distance_km"] < 0)).sum()),
        "missing_cells": missing_cells(d),
        "weather_text_na": int((d["weather"] == "NA").sum()),
        "dmy_dates": int(d["order_ts"].astype(str).str.contains("/", regex=False).sum()),
        "city_variants": int((~d["city"].isin(CITIES)).sum()),
        "value_as_text": int(d["order_value_inr"].astype(str).str.startswith("INR").sum()),
        "ts_outside_window": int(((ts < TS_MIN) | (ts > TS_MAX)).sum()),
        "ts_future": int((ts > pd.Timestamp("2026-12-20 23:59")).sum()),
    }


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """IQR fences on order_value_inr from the TRAINING set, applied to both sets. Rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "lower": lo, "upper": hi}


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Medians (numeric) and mode (weather) learned on train only, applied to both."""
    params = {c: float(train[c].median()) for c in IMPUTE_NUM}
    params["weather"] = train["weather"].mode().iloc[0]
    train, test = train.copy(), test.copy()
    for d in (train, test):
        for c in IMPUTE_NUM:
            d[c] = d[c].fillna(params[c])
        d["weather"] = d["weather"].fillna(params["weather"])
        assert d[MISSING_COLS].isna().sum().sum() == 0, "missing values remain after imputation"
    return train, test, params