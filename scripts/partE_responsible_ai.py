"""Part E: drift, fairness, privacy table, oversight bands, model cards, decision records, final report.
Run: PYTHONPATH=. python scripts/partE_responsible_ai.py"""
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import src.features  # noqa: F401
from mlops.drift import drift_table, make_shifted
from src.reporting import md_table

os.makedirs("docs", exist_ok=True)
os.makedirs("reports/partE_sections", exist_ok=True)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
cancel, eta = joblib.load("models/cancel_pipeline.joblib"), joblib.load("models/eta_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
thr = float(thr_info["threshold"])

# ------------------------------------------------ drift
dt_a = drift_table(train, test)
shifted, n_relabel, n_heavy = make_shifted(test)
dt_b = drift_table(train, shifted)
print("(a) train vs test\n", dt_a.to_string(index=False))
print("(b) train vs shifted test\n", dt_b.to_string(index=False))
dist_a = float(dt_a.loc[dt_a.feature == "distance_km", "PSI"].iloc[0])
dist_b = float(dt_b.loc[dt_b.feature == "distance_km", "PSI"].iloc[0])
assert dt_a["PSI"].max() <= 0.2 and dist_b > 0.2, (dt_a["PSI"].max(), dist_b)
print(f"Drift assertions passed: unshifted max PSI = {dt_a['PSI'].max():.4f} (<= 0.2); shifted distance_km PSI = {dist_b:.3f} (> 0.2)")
S_DRIFT = ["## 4. Drift detection", "",
           "Reference = `data/train.csv`. Two-sample Kolmogorov-Smirnov test and PSI (10 reference-quantile bins, duplicate edges dropped, 1e-4 "
           "added to empty bins; missing numeric values ignored; weather PSI over clear / rain / heavy_rain / missing). `prep_time_min` is "
           "excluded from the model but still monitored as a data input. Flags: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant drift.", "",
           "**(a) reference vs `data/test.csv`**", "", md_table(dt_a), "",
           f"**(b) reference vs shifted test copy** (`distance_km` + 4; {n_relabel} rows relabelled `heavy_rain` so that it is exactly "
           f"{n_heavy} of {len(shifted)} rows = 25%; seed 42)", "", md_table(dt_b), "",
           "Retraining rule (draft - rewrite in your own words): investigate when any model feature reaches PSI 0.1-0.2 and retrain when any model "
           "feature exceeds PSI 0.2 in two consecutive weekly checks, or when live precision-recall AUC falls below the model gate. A significant "
           "shift in a monitored non-model input (such as `prep_time_min`) triggers an investigation, not an automatic retrain.", ""]

# ------------------------------------------------ fairness
y = test["cancelled"].to_numpy()
prob = cancel.predict_proba(test)[:, 1]
fl = (prob >= thr).astype(int)
rows = []
for c in sorted(test["city"].unique()):
    m = (test["city"] == c).to_numpy()
    yy, ff = y[m], fl[m]
    tp, fp = int(((ff == 1) & (yy == 1)).sum()), int(((ff == 1) & (yy == 0)).sum())
    pos, neg = int((yy == 1).sum()), int((yy == 0).sum())
    rows.append([c, int(m.sum()), pos, ff.mean(), tp / pos if pos else np.nan, fp / neg if neg else np.nan, tp / (tp + fp) if tp + fp else np.nan])
fair = pd.DataFrame(rows, columns=["city", "orders", "positives", "selection rate", "true-positive rate", "false-positive rate", "precision"])
sr, tpr = fair["selection rate"], fair["true-positive rate"]
dpd, eod, ratio = float(sr.max() - sr.min()), float(tpr.max() - tpr.min()), float(sr.min() / sr.max())
print(fair.to_string(index=False))
print(f"Demographic parity difference {dpd:.3f} | equal-opportunity difference {eod:.3f} | selection ratio {ratio:.3f} (flag if < 0.80)")
S_FAIR = ["### (i) Fairness by city (test set, threshold " + f"{thr:.2f})", "", md_table(fair), "",
          md_table(pd.DataFrame({"measure": ["demographic parity difference (max - min selection rate)", "equal-opportunity difference (max - min TPR)",
                                             "selection ratio (min / max selection rate)"],
                                 "value": [dpd, eod, ratio], "flag": ["-", "-", "FLAGGED (< 0.80)" if ratio < 0.8 else "ok (>= 0.80)"]})), "",
          f"Each city has only about {int(fair['positives'].mean())} test positives, so the true-positive rates are very noisy and differences of this "
          "size can arise by chance. (Interpret honestly in your own words, and propose one mitigation with its trade-off - for example per-city "
          "thresholds or calibration, which equalise selection at the price of a higher total business cost.)", ""]

# ------------------------------------------------ privacy table
CLS = {("orders.csv", c): "direct identifier" for c in ["order_id", "customer_id"]}
CLS.update({("orders.csv", c): "quasi-identifier" for c in ["restaurant_id", "order_ts", "city", "distance_km"]})
CLS.update({("restaurants.csv", "restaurant_id"): "direct identifier", ("customers.csv", "customer_id"): "direct identifier",
            ("customers.csv", "city"): "quasi-identifier", ("interactions.csv", "user_id"): "direct identifier",
            ("interactions.csv", "restaurant_id"): "quasi-identifier", ("tickets.csv", "ticket_id"): "direct identifier",
            ("tickets.csv", "text"): "quasi-identifier", ("anomaly_truth.csv", "order_id"): "direct identifier"})
CLS.update({("customers.csv", c): "quasi-identifier" for c in ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]})
WHY = {"direct identifier": ("points to one person, order or ticket on its own", "never write to logs; pseudonymise or omit"),
       "quasi-identifier": ("can single someone out in combination with other columns (place, time, behaviour, free text)", "log only coarse or bucketed values, or omit"),
       "non-identifying": ("describes the order, restaurant or policy, not a person", "may be logged if useful for monitoring")}
prows = []
for f in ["restaurants.csv", "customers.csv", "orders.csv", "anomaly_truth.csv", "interactions.csv", "tickets.csv"]:
    for c in pd.read_csv(f"data/{f}", nrows=1).columns:
        k = CLS.get((f, c), "non-identifying")
        prows.append([f, c, k, WHY[k][0] + (" (free text may contain names or phone numbers)" if c == "text" else ""), WHY[k][1]])
for f, keys in [("help_center.json", list(json.load(open("data/help_center.json"))[0])),
                ("golden_set.json", list(json.load(open("data/golden_set.json"))[0]))]:
    for c in keys:
        prows.append([f, c + " (key)", "non-identifying", WHY["non-identifying"][0], WHY["non-identifying"][1]])
priv = pd.DataFrame(prows, columns=["file", "column / key", "class", "reason", "decision for prediction logs"])
S_PRIV = ["### (ii) Privacy: classification of every column of every data file", "", md_table(priv), "",
          "Pseudonymisation replaces an identifier with a stable token (for example a salted hash) so records can still be linked, while the key "
          "to reverse it is kept elsewhere; anonymisation removes or aggregates identifying detail so that a person can no longer be identified at "
          "all, even by linking. **Decision:** prediction logs store **no identifiers at all** (anonymous by omission): only timestamp, model "
          "version, endpoint, prediction, confidence and latency - no customer_id, order_id, free text or request body. If an identifier is ever "
          "needed for debugging, store a salted-hash pseudonym with the salt kept outside the repository and a short retention period.", ""]

# ------------------------------------------------ oversight bands (thresholds from the Stage 2 cost sweep)
ytr = train["cancelled"].to_numpy()
oof = cross_val_predict(clone(cancel), train, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
t_high = None
for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
    sel = oof >= t
    if t > thr and sel.sum() >= 20 and ytr[sel].mean() >= 0.5:
        t_high = float(t)
        break
t_high_src = "lowest threshold above the cost-optimal one where training out-of-fold precision reaches 50% (a call is then right more often than wrong)"
if t_high is None:
    t_high, t_high_src = 0.80, "fallback 0.80 (out-of-fold precision never reached 50% with at least 20 flagged orders)"
bands = [("low risk: no action", prob < thr), ("medium risk: proactive confirmation message", (prob >= thr) & (prob < t_high)),
         ("high risk: human support call", prob >= t_high)]
brows = []
for name, m in bands:
    n, canc = int(m.sum()), int(y[m].sum())
    cost = (120 * canc if name.startswith("low") else 15 * (n - canc)) / len(y) * 1000
    brows.append([name, f"{thr:.2f}" if name.startswith("low") else (f"{thr:.2f} to < {t_high:.2f}" if name.startswith("medium") else f">= {t_high:.2f}"),
                  n / len(y) * 1000, canc / len(y) * 1000, cost])
over = pd.DataFrame(brows, columns=["band", "probability range" if False else "cut", "orders per 1,000", "cancellations per 1,000", "cost INR per 1,000 orders"])
over.loc[0, "cut"] = f"< {thr:.2f}"
S_OVER = ["### (iv) Human oversight policy", "",
          f"Bands: the lower cut is the cost-optimal threshold from the Stage 2 sweep ({thr:.2f}); the upper cut {t_high:.2f} is the {t_high_src}. "
          "Volumes are measured on the test set. Cost uses the brief's cost model: INR 120 per cancellation that is not flagged, INR 15 per "
          "flagged order that would have completed.", "", md_table(over), "",
          "Cost implication (draft - rewrite): the low band carries the missed-cancellation cost, so it must stay small and be monitored; the "
          "medium band is a cheap automated message; the high band is the only band that uses human time, so its size sets the staffing need.", ""]

# ------------------------------------------------ model cards and decisions
log = pd.read_csv("experiments/experiment_log.csv")
fin = log[log.run_id == "FINAL"].iloc[0]
base_rmse = float(np.sqrt(np.mean((test["delivery_time_min"] - train["delivery_time_min"].mean()) ** 2)))
pe = eta.predict(test)
test = test.assign(pe=pe)
city_rmse = test.groupby("city").apply(lambda g: pd.Series({"RMSE": float(np.sqrt(np.mean((g["delivery_time_min"] - g["pe"]) ** 2)))}), include_groups=False).reset_index()
pr_auc = float(average_precision_score(y, prob))
cost_test = (120 * int(((fl == 0) & (y == 1)).sum()) + 15 * int(((fl == 1) & (y == 0)).sum())) / len(y) * 1000
rec = float(((fl == 1) & (y == 1)).sum() / y.sum())
prec = float(((fl == 1) & (y == 1)).sum() / max(1, fl.sum()))
open("docs/model_card_eta.md", "w").write("\n".join([
    "# Model card - delivery-time (ETA) model", "",
    "## Intended use", "Show customers an estimated delivery time at order time. Not for staff performance management or pricing.", "",
    "## Training data", f"Synthetic orders (seed 2026), Jan-Apr 2026, 5 cities; {len(train)} training rows from `data/train.csv` (cleaned, 80% split). "
    "Features known at order time only; `prep_time_min`, `refund_issued`, `cancelled` are excluded (see the leakage register in reports/partB_eta_model.md).", "",
    "## Model", f"{fin['model']} regression inside a scikit-learn pipeline whose first step is `build_features`; chosen by lowest 5-fold CV RMSE.", "",
    "## Metrics (test set, evaluated once)", md_table(pd.DataFrame({"metric": ["RMSE (min)", "MAE (min)", "R2", "baseline RMSE (min)"],
                                                                  "value": [float(fin['test_rmse']), float(fin['test_mae']), float(fin['test_r2']), base_rmse]})), "",
    "By city:", "", md_table(city_rmse), "",
    "## Limitations", "Synthetic data with a mostly linear generating process; error grows with distance (see the band table in the Stage 1 report); "
    "no traffic, festival or restaurant-outage signals; a distribution shift in distance or weather degrades it (see drift section).", "",
    "## Ethical considerations", "An over-optimistic ETA is a promise the platform may break; show a range, not a point. No personal attributes are used. "
    "(Review and edit in your own words.)", ""]))
open("docs/model_card_cancel_risk.md", "w").write("\n".join([
    "# Model card - cancellation-risk classifier", "",
    "## Intended use", "Flag orders likely to be cancelled so operations can confirm them proactively. Decision support only: a flag triggers a "
    "confirmation, never a penalty for the customer.", "",
    "## Training data", f"{len(train)} training orders, positive rate {ytr.mean():.4f}; same split and leak-free features as the ETA model.", "",
    "## Model", f"{thr_info['model']}; threshold {thr:.2f} chosen by business cost (INR 120 per missed cancellation, INR 15 per unnecessary flag) on training "
    "out-of-fold predictions. A PyTorch MLP challenger was tested and not adopted.", "",
    "## Metrics (test set)", md_table(pd.DataFrame({"metric": ["PR-AUC", "recall at threshold", "precision at threshold", "cost INR per 1,000 orders", "no-skill PR-AUC"],
                                                   "value": [pr_auc, rec, prec, cost_test, float(y.mean())]})), "",
    "By city:", "", md_table(fair), "",
    "## Limitations", "Weak ranking signal (PR-AUC about 0.3): most flags are false alarms, which the INR 15 cost tolerates. Very few positives per city "
    "make segment metrics noisy. Probabilities are not calibrated (class-weighted training).", "",
    "## Ethical considerations", "City is a model input and a proxy for neighbourhood demographics; fairness by city is monitored (selection ratio "
    f"{ratio:.2f}). Payment mode (cash on delivery) raises risk and must not lead to automatic denial of service. (Review and edit in your own words.)", ""]))
DR = [("DR-1 Exclude `prep_time_min` from the models", "The actual kitchen time is only known after the food is prepared, i.e. after the estimate is shown.",
       "Use the restaurant's average prep time (`avg_prep_min`) instead; keep `rider_load`, which is known at assignment.",
       "Slightly lower accuracy than with the leaky value, but training and serving see the same information."),
      ("DR-2 Choose the cancel threshold by business cost", "Accuracy is misleading at a 6.5% positive rate and a missed cancellation costs 8x a false alarm.",
       f"Sweep thresholds 0.05-0.95 on training out-of-fold probabilities and take the cheapest ({thr:.2f}).", "Lower expected cost than 0.5 but many false alarms."),
      ("DR-3 Serve XGBoost, not the neural network", "The MLP had lower test PR-AUC and recall and no cost advantage.",
       "Serve the XGBoost pipeline; keep the MLP as a documented challenger.", "Simpler, explainable with SHAP, no PyTorch needed at serving time."),
      ("DR-4 Local deterministic stub for the language model in serving", "Keeps the API and container small, offline and reproducible.",
       "Serve /support/ask with retrieval, threshold guard and output guard; the stub returns the top retrieved policy text verbatim.",
       "Answers are exact policy text but not conversational; a real model can be enabled by unsetting USE_STUB.")]
dec = ["# Decision records", ""]
for t, c, d_, s in DR:
    dec += [f"## {t}", f"- **Context:** {c}", f"- **Decision:** {d_}", f"- **Consequence:** {s}", ""]
dec += ["## Risk register", "", md_table(pd.DataFrame([
    ["Covariate drift (distance, weather)", "medium", "high", "weekly KS/PSI checks; retrain rule (see drift section)"],
    ["Many false alarms overload operations", "high", "medium", "cost-based threshold; tiered oversight bands"],
    ["City-level unfairness hidden by small samples", "medium", "medium", "monitor selection ratio; collect more positives before acting"],
    ["Prompt injection or unsupported answers from the assistant", "medium", "high", "two-level input guard, similarity threshold, output guard"],
    ["Personal data in logs", "low", "high", "no identifiers or request bodies logged"],
    ["Model file from an untrusted source executes code (pickle)", "low", "high", "load only files built by this repository; hash recorded in reports"]],
    columns=["risk", "likelihood", "impact", "mitigation"])), ""]
open("docs/decisions.md", "w").write("\n".join(dec))

# ------------------------------------------------ final report
S_API = ["## 1. API", "",
         "`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. "
         "Pydantic bodies are validated (items >= 1, weather in {clear, rain, heavy_rain}). Models are loaded once at start-up. Both saved pipelines "
         "start with `build_features` (`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`), so training and serving share one code "
         "path. `tests/api_checks.py` asserts status 200, the 422 case, equality of API and offline predictions within 1e-9, and a refused injection; "
         "its output is in `docs/verification_log.md`.", "",
         "## 2. Packaging and release gates", "",
         "`requirements.txt` is pinned; the `Dockerfile` starts from `python:3.12-slim`, sets a working directory, installs requirements before copying "
         "the code, and starts Uvicorn on 0.0.0.0:8000. `mlops/pipeline_gates.py` has a data-quality, a model and an output gate and exits non-zero on "
         "failure; the passing and the deliberately failing run are in the verification log. The 5% minority-share floor is a configurable argument "
         "because a naturally rare event can legitimately sit near it, so the floor is relaxed to avoid blocking a correct model.", ""]
S_SERV = open("reports/partE_sections/01_serving.md").read().replace("## 1. Structured logging", "## 3. Structured logging")
S_RAI = ["## 5. Responsible AI", ""] + S_FAIR + S_PRIV + ["### (iii) Documentation", "",
         "`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (four decision records and a risk register).", ""] + S_OVER
open("reports/partE_serving_and_responsible_ai.md", "w").write(
    "# Part E - Serving, MLOps and responsible AI\n\n" + "\n".join(S_API) + "\n" + S_SERV + "\n\n" + "\n".join(S_DRIFT) + "\n" + "\n".join(S_RAI))
print("Wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_*.md, docs/decisions.md")