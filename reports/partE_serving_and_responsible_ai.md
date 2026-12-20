# Part E - Serving, MLOps and responsible AI

## 1. API

`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Pydantic bodies are validated (items >= 1, weather in {clear, rain, heavy_rain}). Models are loaded once at start-up. Both saved pipelines start with `build_features` (`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`), so training and serving share one code path. `tests/api_checks.py` asserts status 200, the 422 case, equality of API and offline predictions within 1e-9, and a refused injection; its output is in `docs/verification_log.md`.

## 2. Packaging and release gates

`requirements.txt` is pinned; the `Dockerfile` starts from `python:3.12-slim`, sets a working directory, installs requirements before copying the code, and starts Uvicorn on 0.0.0.0:8000. `mlops/pipeline_gates.py` has a data-quality, a model and an output gate and exits non-zero on failure; the passing and the deliberately failing run are in the verification log. The 5% minority-share floor is a configurable argument because a naturally rare event can legitimately sit near it, so the floor is relaxed to avoid blocking a correct model.

## 3. Structured logging and latency

Every prediction request appends one JSON line (timestamp, model version, endpoint, prediction, confidence, latency in ms; never the request body, personal data or keys) to `logs/predictions.jsonl` (git-ignored; samples are in `docs/verification_log.md`). `mlops/monitoring.py` holds a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.

200 simulated requests through the test client: P50 = 4.50 ms, P95 = 5.45 ms, P99 = 9.11 ms. Counter: 200 predictions, 0 errors; gauge: 0.250.

(One sentence in your own words: why the P99 matters more than the average - the slowest 1% of requests are what unlucky customers actually experience, and an average hides them.)


## 4. Drift detection

Reference = `data/train.csv`. Two-sample Kolmogorov-Smirnov test and PSI (10 reference-quantile bins, duplicate edges dropped, 1e-4 added to empty bins; missing numeric values ignored; weather PSI over clear / rain / heavy_rain / missing). `prep_time_min` is excluded from the model but still monitored as a data input. Flags: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant drift.

**(a) reference vs `data/test.csv`**

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | nan | nan | 0.0007 | no drift |

**(b) reference vs shifted test copy** (`distance_km` + 4; 414 rows relabelled `heavy_rain` so that it is exactly 598 of 2392 rows = 25%; seed 42)

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | nan | nan | 0.2326 | significant drift |

Retraining rule (draft - rewrite in your own words): investigate when any model feature reaches PSI 0.1-0.2 and retrain when any model feature exceeds PSI 0.2 in two consecutive weekly checks, or when live precision-recall AUC falls below the model gate. A significant shift in a monitored non-model input (such as `prep_time_min`) triggers an investigation, not an automatic retrain.

## 5. Responsible AI

### (i) Fairness by city (test set, threshold 0.55)

| city | orders | positives | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.2066 | 0.6364 | 0.1773 | 0.1963 |
| Delhi | 450 | 25 | 0.1800 | 0.5600 | 0.1576 | 0.1728 |
| Hyderabad | 426 | 29 | 0.1925 | 0.6552 | 0.1587 | 0.2317 |
| Mumbai | 525 | 29 | 0.2438 | 0.6897 | 0.2177 | 0.1562 |
| Pune | 473 | 41 | 0.1987 | 0.5610 | 0.1644 | 0.2447 |

| measure | value | flag |
|---|---|---|
| demographic parity difference (max - min selection rate) | 0.0638 | - |
| equal-opportunity difference (max - min TPR) | 0.1297 | - |
| selection ratio (min / max selection rate) | 0.7383 | FLAGGED (< 0.80) |

Each city has only about 31 test positives, so the true-positive rates are very noisy and differences of this size can arise by chance. (Interpret honestly in your own words, and propose one mitigation with its trade-off - for example per-city thresholds or calibration, which equalise selection at the price of a higher total business cost.)

### (ii) Privacy: classification of every column of every data file

| file | column / key | class | reason | decision for prediction logs |
|---|---|---|---|---|
| restaurants.csv | restaurant_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| restaurants.csv | cuisine | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| restaurants.csv | rating | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| restaurants.csv | avg_prep_min | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| restaurants.csv | price_tier | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| customers.csv | customer_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| customers.csv | city | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| customers.csv | monthly_orders | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| customers.csv | avg_order_value_inr | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| customers.csv | promo_share | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| customers.csv | late_night_share | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| orders.csv | order_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| orders.csv | customer_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| orders.csv | restaurant_id | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| orders.csv | order_ts | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| orders.csv | city | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| orders.csv | items | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | order_value_inr | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | distance_km | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| orders.csv | prep_time_min | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | rider_load | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | weather | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | payment_mode | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | promo_used | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | delivery_time_min | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | cancelled | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| orders.csv | refund_issued | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| anomaly_truth.csv | order_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| interactions.csv | user_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| interactions.csv | restaurant_id | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) | log only coarse or bucketed values, or omit |
| interactions.csv | rating | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| tickets.csv | ticket_id | direct identifier | points to one person, order or ticket on its own | never write to logs; pseudonymise or omit |
| tickets.csv | text | quasi-identifier | can single someone out in combination with other columns (place, time, behaviour, free text) (free text may contain names or phone numbers) | log only coarse or bucketed values, or omit |
| tickets.csv | category | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| help_center.json | doc_id (key) | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| help_center.json | text (key) | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| golden_set.json | question (key) | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |
| golden_set.json | expected_doc_id (key) | non-identifying | describes the order, restaurant or policy, not a person | may be logged if useful for monitoring |

Pseudonymisation replaces an identifier with a stable token (for example a salted hash) so records can still be linked, while the key to reverse it is kept elsewhere; anonymisation removes or aggregates identifying detail so that a person can no longer be identified at all, even by linking. **Decision:** prediction logs store **no identifiers at all** (anonymous by omission): only timestamp, model version, endpoint, prediction, confidence and latency - no customer_id, order_id, free text or request body. If an identifier is ever needed for debugging, store a salted-hash pseudonym with the salt kept outside the repository and a short retention period.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (four decision records and a risk register).

### (iv) Human oversight policy

Bands: the lower cut is the cost-optimal threshold from the Stage 2 sweep (0.55); the upper cut 0.87 is the lowest threshold above the cost-optimal one where training out-of-fold precision reaches 50% (a call is then right more often than wrong). Volumes are measured on the test set. Cost uses the brief's cost model: INR 120 per cancellation that is not flagged, INR 15 per flagged order that would have completed.

| band | cut | orders per 1,000 | cancellations per 1,000 | cost INR per 1,000 orders |
|---|---|---|---|---|
| low risk: no action | < 0.55 | 794.3144 | 25.0836 | 3010.0334 |
| medium risk: proactive confirmation message | 0.55 to < 0.87 | 189.3813 | 31.7726 | 2364.1304 |
| high risk: human support call | >= 0.87 | 16.3043 | 8.7793 | 112.8763 |

Cost implication (draft - rewrite): the low band carries the missed-cancellation cost, so it must stay small and be monitored; the medium band is a cheap automated message; the high band is the only band that uses human time, so its size sets the staffing need.
