## 1. Structured logging and latency

Every prediction request appends one JSON line (timestamp, model version, endpoint, prediction, confidence, latency in ms; never the request body, personal data or keys) to `logs/predictions.jsonl` (git-ignored; samples are in `docs/verification_log.md`). `mlops/monitoring.py` holds a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.

200 simulated requests through the test client: P50 = 4.50 ms, P95 = 5.45 ms, P99 = 9.11 ms. Counter: 200 predictions, 0 errors; gauge: 0.250.

(One sentence in your own words: why the P99 matters more than the average - the slowest 1% of requests are what unlucky customers actually experience, and an average hides them.)
