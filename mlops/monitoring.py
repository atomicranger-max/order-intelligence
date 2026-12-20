"""Metrics: counter (predictions, errors), gauge (share of last 100 cancel-risk predictions flagged), latency distribution."""
import threading
from collections import deque

import numpy as np


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.total_predictions = 0                  # counter
        self.total_errors = 0                       # counter
        self._recent_flags = deque(maxlen=100)      # backing store of the gauge
        self._latencies = []                        # latency distribution (ms)

    def record(self, latency_ms: float, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self._latencies.append(float(latency_ms))
            if flagged is not None:
                self._recent_flags.append(int(flagged))

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    def flagged_share(self):                        # gauge
        with self._lock:
            return float(np.mean(self._recent_flags)) if self._recent_flags else 0.0

    def latency_percentiles(self):
        with self._lock:
            if not self._latencies:
                return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
            a = np.asarray(self._latencies)
            return {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100_cancel_predictions": self.flagged_share(),
                "latency_ms": self.latency_percentiles()}


METRICS = Metrics()