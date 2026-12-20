# Decision records

## DR-1 Exclude `prep_time_min` from the models
- **Context:** The actual kitchen time is only known after the food is prepared, i.e. after the estimate is shown.
- **Decision:** Use the restaurant's average prep time (`avg_prep_min`) instead; keep `rider_load`, which is known at assignment.
- **Consequence:** Slightly lower accuracy than with the leaky value, but training and serving see the same information.

## DR-2 Choose the cancel threshold by business cost
- **Context:** Accuracy is misleading at a 6.5% positive rate and a missed cancellation costs 8x a false alarm.
- **Decision:** Sweep thresholds 0.05-0.95 on training out-of-fold probabilities and take the cheapest (0.55).
- **Consequence:** Lower expected cost than 0.5 but many false alarms.

## DR-3 Serve XGBoost, not the neural network
- **Context:** The MLP had lower test PR-AUC and recall and no cost advantage.
- **Decision:** Serve the XGBoost pipeline; keep the MLP as a documented challenger.
- **Consequence:** Simpler, explainable with SHAP, no PyTorch needed at serving time.

## DR-4 Local deterministic stub for the language model in serving
- **Context:** Keeps the API and container small, offline and reproducible.
- **Decision:** Serve /support/ask with retrieval, threshold guard and output guard; the stub returns the top retrieved policy text verbatim.
- **Consequence:** Answers are exact policy text but not conversational; a real model can be enabled by unsetting USE_STUB.

## Risk register

| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Covariate drift (distance, weather) | medium | high | weekly KS/PSI checks; retrain rule (see drift section) |
| Many false alarms overload operations | high | medium | cost-based threshold; tiered oversight bands |
| City-level unfairness hidden by small samples | medium | medium | monitor selection ratio; collect more positives before acting |
| Prompt injection or unsupported answers from the assistant | medium | high | two-level input guard, similarity threshold, output guard |
| Personal data in logs | low | high | no identifiers or request bodies logged |
| Model file from an untrusted source executes code (pickle) | low | high | load only files built by this repository; hash recorded in reports |
