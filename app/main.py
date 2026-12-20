"""FastAPI service: ETA, cancel-risk and support assistant behind one API."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # macOS: torch + xgboost OpenMP clash
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("USE_STUB", "1")                   # serve with the deterministic stub unless overridden
try:
    import torch  # noqa: F401  (import torch before xgboost)
except Exception:
    pass
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import src.features  # noqa: F401  (build_features must be importable to unpickle the pipelines)
from mlops.monitoring import METRICS
from src.features import CAT_COLS, NUM_COLS

STATE = {}
REFUSAL = "I don't have information about that. Please contact support."


def _sha12(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app):
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")          # models are loaded ONCE, at start-up
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    STATE["thr"] = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    STATE["eta_v"] = "eta-" + _sha12("models/eta_pipeline.joblib")
    STATE["cancel_v"] = "cancel-" + _sha12("models/cancel_pipeline.joblib")
    test = pd.read_csv("data/test.csv")                                # nominal 80% error band for the ETA log line
    STATE["eta_band"] = float(np.quantile(np.abs(test["delivery_time_min"] - STATE["eta"].predict(test)), 0.8))
    try:
        from app.assistant import retriever
        retriever()                                                    # warm the retriever
    except Exception as e:
        print("Support assistant not warmed up:", repr(e)[:120])
    yield


app = FastAPI(title="Order Intelligence API", lifespan=lifespan)


class OrderIn(BaseModel):
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", examples=["2026-03-14 20:15"])
    restaurant_id: int = Field(ge=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    promo_used: int = Field(ge=0, le=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def log_prediction(endpoint, version, prediction, confidence, t0, flagged=None, extra=None):
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(ms, flagged)
    os.makedirs("logs", exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": version, "endpoint": endpoint,
            "prediction": prediction, "confidence": confidence, "latency_ms": round(ms, 3)}
    if extra:
        line.update(extra)
    with open("logs/predictions.jsonl", "a") as f:      # never the request body, personal data or keys
        f.write(json.dumps(line) + "\n")


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API (ETA, cancel-risk, support assistant)."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    feats = NUM_COLS + CAT_COLS
    return {"models": {
        "eta": {"name": type(STATE["eta"].named_steps["model"]).__name__, "version": STATE["eta_v"], "features": feats},
        "cancel_risk": {"name": type(STATE["cancel"].named_steps["model"]).__name__, "version": STATE["cancel_v"],
                        "features": feats, "threshold": STATE["thr"]},
        "support_assistant": {"generator": "deterministic stub" if os.environ.get("USE_STUB") == "1" else "Qwen2.5-0.5B-Instruct",
                              "retrieval": "hybrid + cross-encoder", "guardrails": ["input", "harm policy", "similarity threshold", "output"]}}}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(o: OrderIn):
    t0 = time.perf_counter()
    try:
        y = float(STATE["eta"].predict(pd.DataFrame([o.model_dump()]))[0])
    except Exception:
        METRICS.record_error()
        raise HTTPException(status_code=500, detail="prediction failed")
    log_prediction("/predict/eta", STATE["eta_v"], round(y, 3), 0.8, t0, extra={"interval_min": round(STATE["eta_band"], 2)})
    return {"eta_minutes": y, "model_version": STATE["eta_v"]}


@app.post("/predict/cancel-risk")
def predict_cancel(o: OrderIn):
    t0 = time.perf_counter()
    try:
        p = float(STATE["cancel"].predict_proba(pd.DataFrame([o.model_dump()]))[0, 1])
    except Exception:
        METRICS.record_error()
        raise HTTPException(status_code=500, detail="prediction failed")
    flag = int(p >= STATE["thr"])
    log_prediction("/predict/cancel-risk", STATE["cancel_v"], round(p, 5), round(max(p, 1 - p), 5), t0, flagged=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["thr"], "model_version": STATE["cancel_v"]}


@app.post("/support/ask")
def support(a: AskIn):
    t0 = time.perf_counter()
    try:
        from app.assistant import support_ask
        res = support_ask(a.question)
    except Exception:       # e.g. Chroma store or model download missing inside the container
        METRICS.record_error()
        res = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": {"note": "assistant unavailable"}}
    log_prediction("/support/ask", "support-assistant-v1", "refused" if res["refused"] else "answered", None, t0)
    return res