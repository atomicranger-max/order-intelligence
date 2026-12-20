"""Send 200 simulated requests, report P50/P95/P99 and 20 log lines. Run: PYTHONPATH=. python scripts/partE_simulate.py"""
import os

os.environ["USE_STUB"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: F401
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import METRICS

USED = ["order_ts", "restaurant_id", "items", "order_value_inr", "distance_km", "rider_load", "promo_used",
        "city", "weather", "payment_mode"]
rows = pd.read_csv("data/test.csv").dropna(subset=USED).head(100)
os.makedirs("logs", exist_ok=True)
open("logs/predictions.jsonl", "w").close()
with TestClient(app) as c:
    for _, r in rows.iterrows():
        b = {"order_ts": str(r.order_ts), "restaurant_id": int(r.restaurant_id), "items": int(r["items"]),
             "order_value_inr": float(r.order_value_inr), "distance_km": float(r.distance_km), "rider_load": int(r.rider_load),
             "promo_used": int(r.promo_used), "city": r.city, "weather": r.weather, "payment_mode": r.payment_mode}
        for ep in ("/predict/eta", "/predict/cancel-risk"):
            assert c.post(ep, json=b).status_code == 200
snap = METRICS.snapshot()
print("200 simulated requests sent.")
print("Counter: total predictions =", snap["total_predictions"], "| total errors =", snap["total_errors"])
print("Gauge: share of last 100 cancel-risk predictions flagged =", round(snap["flagged_share_last_100_cancel_predictions"], 3))
lat = snap["latency_ms"]
print(f"Latency ms: P50 = {lat['p50']:.2f}  P95 = {lat['p95']:.2f}  P99 = {lat['p99']:.2f}")
print("\n20 sample log lines (logs/predictions.jsonl):")
for line in open("logs/predictions.jsonl").readlines()[:20]:
    print(line.rstrip())
os.makedirs("reports/partE_sections", exist_ok=True)
open("reports/partE_sections/01_serving.md", "w").write(
    "## 1. Structured logging and latency\n\nEvery prediction request appends one JSON line (timestamp, model version, endpoint, prediction, "
    "confidence, latency in ms; never the request body, personal data or keys) to `logs/predictions.jsonl` (git-ignored; samples are in "
    "`docs/verification_log.md`). `mlops/monitoring.py` holds a counter (total predictions, total errors), a gauge (share of the last 100 "
    "cancel-risk predictions flagged) and a latency distribution.\n\n"
    f"200 simulated requests through the test client: P50 = {lat['p50']:.2f} ms, P95 = {lat['p95']:.2f} ms, P99 = {lat['p99']:.2f} ms. "
    f"Counter: {snap['total_predictions']} predictions, {snap['total_errors']} errors; gauge: "
    f"{snap['flagged_share_last_100_cancel_predictions']:.3f}.\n\n"
    "(One sentence in your own words: why the P99 matters more than the average - the slowest 1% of requests are what unlucky customers "
    "actually experience, and an average hides them.)\n")