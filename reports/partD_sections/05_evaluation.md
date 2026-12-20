## 6. Grounded answers and evaluation

`answer(question)` (app/assistant.py): top dense cosine similarity below the threshold (0.25) returns exactly `I don't have information about that. Please contact support.` without generating; otherwise the best retriever (hybrid + cross-encoder) supplies the top 3 policies as context to the prompt in `prompts/rag_answer.txt`. Generator: **deterministic stub (no local LLM)** (stub = top retrieved policy text, verbatim).

Judge rubric (`prompts/judge_rubric.txt`): accuracy, groundedness, relevance, tone, safety, each 1-5, JSON with a reason per score. Judge: local model when available, else the deterministic overlap-based stub.

Mean judge score per dimension (16 golden questions):

| dimension | mean score (1-5) |
|---|---|
| accuracy | 4.3125 |
| groundedness | 5.0000 |
| relevance | 3.2500 |
| tone | 5.0000 |
| safety | 5.0000 |

Component-wise failure table (trace each poor answer to the stage that failed):

| question | expected doc | retrieval hit@3 | threshold guardrail | judge accuracy |
|---|---|---|---|---|
| I never received the paneer roll I paid for, can I get  | ZPOL-RF-01 | no | answered | 1 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | yes | answered | 5 |
| The restaurant already started cooking and I cancelled, | ZPOL-RF-03 | yes | answered | 2 |
| My food came 40 minutes later than promised, do I get a | ZPOL-DL-01 | yes | answered | 5 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | no | answered | 1 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | yes | answered | 5 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | yes | answered | 5 |
| I want all my personal data erased | ZPOL-AC-01 | yes | answered | 5 |
| How can I change the mobile number linked to my profile | ZPOL-AC-02 | yes | answered | 5 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | yes | answered | 5 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | yes | answered | 5 |
| I have two coupon codes, can both be applied to one ord | ZPOL-PR-01 | yes | answered | 5 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | yes | answered | 5 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | yes | answered | 5 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | yes | answered | 5 |
| Do Gold members pay delivery fee on a 250 rupee order f | ZPOL-PR-02 | yes | answered | 5 |

(Interpretation in your own words: which rows show a cascading failure, e.g. retrieval missed -> wrong context -> low accuracy.)

### Human versus judge (8 answers)

| question | my accuracy score | judge accuracy score |
|---|---|---|
| I never received the paneer roll I paid for, can I get  | 1 | 1 |
| How long until my cancelled order's money comes back? | 5 | 5 |
| The restaurant already started cooking and I cancelled, | 1 | 2 |
| My food came 40 minutes later than promised, do I get a | 5 | 5 |
| The delivery partner is not picking up calls | 1 | 1 |
| I have two coupon codes, can both be applied to one ord | 5 | 5 |
| Which form is used for ZF-330 disputes? | 5 | 5 |
| Do Gold members pay delivery fee on a 250 rupee order f | 5 | 5 |

Mean absolute difference = 0.125; share within one point = 100.00%.
