# Order Intelligence: ETA, cancellation risk, segmentation, support assistant, serving

One reproducible repository for the Order Intelligence capstone (synthetic data, generator seed 2026; every other script uses seed 42). It builds a
cleaned and audited order dataset, a delivery-time (ETA) model, a cancellation-risk classifier with a PyTorch challenger, customer segments, anomaly
detection and a recommender, a retrieval-augmented support assistant with guardrails, and a served, monitored, fairness-checked API.

## Environment and free-path choices
- **Python:** 3.12 on Apple Silicon macOS. Versions are pinned in `requirements.txt` (`pip install -r requirements.txt`).
- **Language model:** a **deterministic keyword stub** (no local LLM was run) for ticket triage, answer generation and the judge. The stub has the same
  function signature as the model path: keyword rules for triage, the top retrieved policy text returned verbatim for answers, and an overlap-based scorer
  for the judge. The API serves with the stub (`USE_STUB=1`). Because the stub ignores prompt text, the zero-shot and few-shot triage results are identical
  by construction (see `reports/partD_support_assistant.md`).
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, normalised), run locally.
- **Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, run locally.
- **Vector store:** ChromaDB, in-process, cosine distance, persisted to `chroma_store/` (git-ignored; rebuilt by `scripts/partD_build_index.py`).
- **Docker:** not available on the author's machine. The `Dockerfile` is committed and graded by reading it; the same API was run locally with Uvicorn
  and `/health` was called (see `docs/verification_log.md`).
- **macOS note:** PyTorch and XGBoost each bundle an OpenMP runtime and can crash together. Scripts and the API set `KMP_DUPLICATE_LIB_OK=TRUE` and
  `OMP_NUM_THREADS=1` and import `torch` before XGBoost.

## Repository layout
| Path | Contents |
|---|---|
| `data/` | `generate_data.py`, all generated files, `train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`, `oos_questions.json`, `human_grading.json` |
| `src/` | `cleaning.py`, `features.py` (`build_features`), `retrieval.py`, `llm.py`, `reporting.py` |
| `scripts/` | one runnable script per Part (`partA_*`, `partB_*`, `partC_*`, `partD_*`, `partE_*`) |
| `reports/` | `partA_data_audit.md`, `partB_eta_model.md`, `partB_cancel_risk.md`, `partB_neural_challenger.md`, `partC_customer_intelligence.md`, `partD_support_assistant.md`, `partE_serving_and_responsible_ai.md` |
| `experiments/` | `experiment_log.csv` |
| `models/` | `eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`, `guard_threshold.json` |
| `prompts/` | triage (zero-shot, few-shot), RAG answer, judge rubric |
| `app/` | `main.py` (FastAPI), `assistant.py`, `triage.py`, `judge.py` |
| `guardrails/` | `input_guard.py`, `output_guard.py` |
| `mlops/` | `pipeline_gates.py`, `monitoring.py`, `drift.py` |
| `tests/` | `api_checks.py` |
| `docs/` | `verification_log.md`, `model_card_eta.md`, `model_card_cancel_risk.md`, `decisions.md` |

## Reproduce everything (from the repository root, in this order)
Every script is run as `PYTHONPATH=. python scripts/<name>.py`.

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | 12,400 raw order rows, 400 duplicates, cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | cleaned rows 11,960; train 9,568 / test 2,392; NumPy vs pandas difference below 1e-6 |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | Lasso chosen; test RMSE 5.573 vs baseline 14.750 (62.2% lower); model file under 25 MB |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | XGBoost best by CV PR-AUC (near-tie); threshold 0.55; test cost 5,487 vs 5,681 INR per 1,000 orders at 0.5 |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | 4,673 parameters (both counts equal); MLP test PR-AUC 0.285 vs 0.311 for XGBoost |
| 6 | `PYTHONPATH=. python scripts/partC_intelligence.py` | K = 3; z-score F1 1.0; item-based RMSE 1.0055 vs 1.1751 global mean |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | 18 vectors, 384-d, unit length; longest text 130 chars, indexed string 142 chars |
| 8 | `USE_STUB=1 PYTHONPATH=. python scripts/partD_triage.py` | accuracy and invalid-output rate for both prompts (stub) |
| 9 | `PYTHONPATH=. python scripts/partD_retrieval_eval.py` | Hit Rate@3 and MRR per retriever; chosen similarity threshold 0.25 |
| 10 | `USE_STUB=1 PYTHONPATH=. python scripts/partD_assistant_eval.py` | guard tables, judge means per dimension, component-wise table |
| 11 | `PYTHONPATH=. python scripts/partE_simulate.py` | P50 / P95 / P99 latency of 200 simulated requests |
| 12 | `PYTHONPATH=. python mlops/pipeline_gates.py` | ALL GATES PASSED (exit status 0) |
| 13 | `PYTHONPATH=. python tests/api_checks.py` | ALL API CHECKS PASSED |
| 14 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | drift, fairness, privacy and oversight tables; model cards and decision records |
| 15 | `bash scripts/partE_verify.sh` | writes `docs/verification_log.md` (API checks, passing and failing gates, latency, 20 log lines, container/Uvicorn evidence) |

Notes: step 8 and 10 assume the stub; drop `USE_STUB=1` to try the local Qwen 2.5 0.5B model (about 1 GB download). Part D scripts download the two
Hugging Face models above on first run. The Chroma store and `logs/predictions.jsonl` are git-ignored and regenerated by the scripts.

## Run the API (new engineer quick start)
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/partD_build_index.py        # run via PYTHONPATH=. python scripts/partD_build_index.py
USE_STUB=1 PYTHONPATH=. uvicorn app.main:app --port 8000
```
Then open `http://localhost:8000/docs` for interactive docs, or `curl localhost:8000/health`. Example: `POST /predict/cancel-risk` with the order body shown in
the docs page. Endpoints: `GET /`, `/health`, `/info`, `/metrics`; `POST /predict/eta`, `/predict/cancel-risk`, `/support/ask`.

Container: `docker build -t order-intel . && docker run -p 8000:8000 order-intel`. The git-ignored Chroma store is not in the image, so `/support/ask` returns
the refusal string with `refused: true` inside the container; the prediction endpoints work normally.

## Data dictionary
| File | Columns and meaning |
|---|---|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins customers.csv; `restaurant_id` joins restaurants.csv; `order_ts` order time as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM); `city` with inconsistent case, stray spaces and the spelling "Bangalore"; `items` number of items; `order_value_inr` basket value in INR, some rows text such as INR 1,240; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (clear, rain, heavy_rain, or the text NA); `payment_mode`; `promo_used` (0/1); `delivery_time_min` target of the ETA model; `cancelled` (0/1) target of the cancellation model; `refund_issued` (0/1) recorded after the order outcome (leaky by construction) |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3) |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments, used in Part C) |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5); a separate rating panel, `user_id` is not the `customer_id` of customers.csv |
| `tickets.csv` | `ticket_id`, `text`, `category` (delivery_delay, refund, wrong_item, payment_failure, food_quality, account) |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each |
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket; used only to score anomaly detectors |
| `oos_questions.json` | 8 out-of-scope questions written for Part D (5 near-domain, 3 far-domain) |

## Notes and limits
- All data is synthetic and produced by `data/generate_data.py`; no real Zomato data, policy or system is involved.
- Model files are pickles/joblib: never load one from an untrusted source, because loading can execute arbitrary code.
- The language-model parts ran on the deterministic stub, so the triage accuracy (1.000 for both prompts) reflects the generator's 30 base complaints and
  the keyword rules, not the quality of the prompts.