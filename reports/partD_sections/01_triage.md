## 1. Prompt-engineered ticket triage

Model: **deterministic stub (no local LLM)** (greedy decoding, `do_sample=False`). Evaluation set: `tickets.sample(100, random_state=42)` (exactly 100 tickets). Few-shot example texts were asserted to be absent from the evaluation sample by comparing text strings.

### zero-shot prompt (`prompts/triage_zero_shot.txt`)

Accuracy **1.000**; invalid-output rate **0.000** (unparsable or invalid labels count as errors).

| category | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0000 | 1.0000 | 18 |
| refund | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 1.0000 | 18 |
| payment_failure | 1.0000 | 1.0000 | 23 |
| food_quality | 1.0000 | 1.0000 | 15 |
| account | 1.0000 | 1.0000 | 13 |

Confusion matrix (rows = true, columns = predicted; invalid outputs are not in the matrix):

| index | pred delivery_delay | pred refund | pred wrong_item | pred payment_failure | pred food_quality | pred account |
|---|---|---|---|---|---|---|
| true delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| true refund | 0 | 13 | 0 | 0 | 0 | 0 |
| true wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| true food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| true account | 0 | 0 | 0 | 0 | 0 | 13 |

### few-shot prompt (`prompts/triage_few_shot.txt`)

Accuracy **1.000**; invalid-output rate **0.000** (unparsable or invalid labels count as errors).

| category | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0000 | 1.0000 | 18 |
| refund | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 1.0000 | 18 |
| payment_failure | 1.0000 | 1.0000 | 23 |
| food_quality | 1.0000 | 1.0000 | 15 |
| account | 1.0000 | 1.0000 | 13 |

Confusion matrix (rows = true, columns = predicted; invalid outputs are not in the matrix):

| index | pred delivery_delay | pred refund | pred wrong_item | pred payment_failure | pred food_quality | pred account |
|---|---|---|---|---|---|---|
| true delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| true refund | 0 | 13 | 0 | 0 | 0 | 0 |
| true wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| true food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| true account | 0 | 0 | 0 | 0 | 0 | 13 |

### What the few-shot examples changed

(Write one paragraph in your own words. Zero-shot accuracy 1.000, few-shot 1.000. Look at which classes' precision/recall moved and at the invalid-output rate. If you ran the stub, say that the stub ignores the prompt text, so the two prompts score the same.)
