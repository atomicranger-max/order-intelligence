"""Release gates. Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train-path data/train.csv] [--min-minority 0.05]
Exits with status 1 if any gate fails. The minority-share floor is configurable because a naturally rare event
(about 6.5% cancellations here) can legitimately sit near it; the default 0.05 is relaxed from a 'balanced' expectation."""
import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

import src.features  # noqa: F401
from src.features import CAT_COLS, NUM_COLS, build_features

EXPECTED_FEATURES = len(NUM_COLS) + len(CAT_COLS)


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def data_gate(path, min_minority):
    print(f"DATA-QUALITY GATE on {path}")
    df = pd.read_csv(path)
    pipe = joblib.load("models/cancel_pipeline.joblib")
    feats = build_features(df, pipe.named_steps["features"].kw_args["freq_counts"])
    X = np.asarray(pipe[:-1].transform(df), dtype=float)
    const = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    share = float(min(df["cancelled"].mean(), 1 - df["cancelled"].mean()))
    return all([
        check("no missing values after the pipeline's imputation", not np.isnan(X).any(), f"{int(np.isnan(X).sum())} NaN cells"),
        check("exact expected feature count", feats.shape[1] == EXPECTED_FEATURES, f"{feats.shape[1]} (expected {EXPECTED_FEATURES})"),
        check("cancelled target is binary", set(df["cancelled"].unique()) == {0, 1}, f"values {sorted(df['cancelled'].unique())}"),
        check("no constant feature", not const, f"constant features: {const}" if const else "none"),
        check("minority-class share", share >= min_minority, f"{share:.4f} (minimum {min_minority})")])


def model_gate():
    print("MODEL GATE")
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    rm = lambda p: float(np.sqrt(mean_squared_error(test["delivery_time_min"], p)))
    base, model = rm(np.full(len(test), train["delivery_time_min"].mean())), rm(eta.predict(test))
    prob = cancel.predict_proba(test)[:, 1]
    pr, rate = float(average_precision_score(test["cancelled"], prob)), float(test["cancelled"].mean())
    return all([
        check("ETA test RMSE at least 30% below baseline", model <= 0.7 * base, f"{model:.3f} vs baseline {base:.3f} ({100 * (1 - model / base):.1f}% lower)"),
        check("cancel PR-AUC at least twice the positive rate", pr >= 2 * rate, f"{pr:.3f} vs 2 x {rate:.4f} = {2 * rate:.4f}"),
        check("predicted probabilities contain no NaN", not np.isnan(prob).any(), f"{int(np.isnan(prob).sum())} NaN")])


def output_gate():
    print("OUTPUT GATE")
    test = pd.read_csv("data/test.csv")
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    import json
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    pe = eta.predict(test)
    return all([
        check("cancel-risk labels are only 0 or 1", set(np.unique(labels)) <= {0, 1}, f"values {sorted(set(labels.tolist()))}"),
        check("ETA predictions are all positive", bool((pe > 0).all()), f"minimum {pe.min():.2f} min")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-path", default="data/train.csv")
    ap.add_argument("--min-minority", type=float, default=0.05)
    a = ap.parse_args()
    results = [data_gate(a.train_path, a.min_minority), model_gate(), output_gate()]
    print("RESULT:", "ALL GATES PASSED" if all(results) else "GATE FAILURE - release blocked")
    sys.exit(0 if all(results) else 1)