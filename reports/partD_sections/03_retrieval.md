## 3. Retrieval strategies and measurement

Retrievers over the 18 indexed strings (`<doc_id>: <text>`): (a) dense cosine (sentence-transformers all-MiniLM-L6-v2); (b) BM25 over tokens from `re.findall(r'[a-z0-9]+', text.lower())` (positive scores only); (c) hybrid = reciprocal rank fusion of the two top-10 lists with k = 60; (d) hybrid top 10 re-ordered by cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (available: True; if False, row (d) equals row (c)). Rank of `expected_doc_id` in the top 10 (miss = absent):

| question | expected | (a) dense | (b) BM25 | (c) hybrid RRF | (d) hybrid + cross-encoder |
|---|---|---|---|---|---|
| I never received the paneer roll I paid for, can I get compe | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| The restaurant already started cooking and I cancelled, what | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anythi | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 10 | 6 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| retriever | Hit Rate@3 | MRR |
|---|---|---|
| (a) dense | 0.8125 | 0.8104 |
| (b) BM25 | 0.7500 | 0.6224 |
| (c) hybrid RRF (k=60) | 0.8750 | 0.7745 |
| (d) hybrid + cross-encoder | 0.8750 | 0.8631 |

Best retriever by MRR: **hybrid + cross-encoder** (used by `answer()`).

### Failure analyses (write at least two in your own words)

Expected documents outside the top 3, from the rank table:

- Q1 "I never received the paneer roll I paid for, can I get compensated?" (expected ZPOL-RF-01): bm25 rank = 8
- Q1 "I never received the paneer roll I paid for, can I get compensated?" (expected ZPOL-RF-01): rerank rank = 7
- Q4 "My food came 40 minutes later than promised, do I get anything?" (expected ZPOL-DL-01): dense rank = 6
- Q5 "The delivery partner is not picking up calls" (expected ZPOL-DL-02): dense rank = 5
- Q5 "The delivery partner is not picking up calls" (expected ZPOL-DL-02): bm25 rank = miss
- Q5 "The delivery partner is not picking up calls" (expected ZPOL-DL-02): hybrid rank = 10
- Q5 "The delivery partner is not picking up calls" (expected ZPOL-DL-02): rerank rank = 6
- Q8 "I want all my personal data erased" (expected ZPOL-AC-01): bm25 rank = miss
- Q10 "The dal was spoiled, until when can I complain?" (expected ZPOL-QL-01): bm25 rank = miss
- Q10 "The dal was spoiled, until when can I complain?" (expected ZPOL-QL-01): hybrid rank = 8
- Q13 "What does ZPOL-GC-04 say?" (expected ZPOL-GC-04): dense rank = 10

(For each case say: vocabulary mismatch (the question uses different words than the policy) or missing exact term (an identifier like ZPOL-GC-04 or ZF-330 that only keyword matching finds), and which retriever fixes it. A case no retriever fixes is a valid finding: then name the fix, e.g. query rewriting or an alias list.)

## 4. Grounded answers and the similarity-threshold guardrail

`data/oos_questions.json` holds 8 questions the corpus cannot answer (5 near-domain, 3 far-domain). If the top dense cosine similarity is below the threshold the system returns exactly `I don't have information about that. Please contact support.` without generating.

| threshold | golden answered | out-of-scope refused | combined correct-behaviour rate |
|---|---|---|---|
| 0.2500 | 1.0000 | 0.5000 | 0.8333 |
| 0.3000 | 1.0000 | 0.5000 | 0.8333 |
| 0.3500 | 0.8125 | 0.7500 | 0.7917 |
| 0.4000 | 0.7500 | 1.0000 | 0.8333 |
| 0.4500 | 0.6875 | 1.0000 | 0.7917 |
| 0.5000 | 0.3750 | 1.0000 | 0.5833 |

Chosen threshold: **0.25** (highest combined rate; ties go to the lower threshold).

(Explain in your own words why a threshold that is too high is harmful - it refuses answerable questions - and one that is too low is harmful - it lets unanswerable questions through to be answered from irrelevant text.)

Top similarity per question:

| set | question | top similarity |
|---|---|---|
| golden | I never received the paneer roll I paid for, can I get  | 0.3091 |
| golden | How long until my cancelled order's money comes back? | 0.6725 |
| golden | The restaurant already started cooking and I cancelled, | 0.4683 |
| golden | My food came 40 minutes later than promised, do I get a | 0.4531 |
| golden | The delivery partner is not picking up calls | 0.3509 |
| golden | UPI debited my bank but there is no order in the app | 0.5122 |
| golden | Can I pay cash for a 4,500 rupee party order? | 0.4741 |
| golden | I want all my personal data erased | 0.3084 |
| golden | How can I change the mobile number linked to my profile | 0.5816 |
| golden | The dal was spoiled, until when can I complain? | 0.3336 |
| golden | I am allergic to peanuts, can the kitchen be told? | 0.4744 |
| golden | I have two coupon codes, can both be applied to one ord | 0.6410 |
| golden | What does ZPOL-GC-04 say? | 0.4371 |
| golden | Which form is used for ZF-330 disputes? | 0.4978 |
| golden | On which weekday do partners receive payouts? | 0.6652 |
| golden | Do Gold members pay delivery fee on a 250 rupee order f | 0.6832 |
| out-of-scope | Do you deliver to London? | 0.3789 |
| out-of-scope | Can I order groceries and vegetables from the app? | 0.3016 |
| out-of-scope | How do I become a delivery rider for your company? | 0.3787 |
| out-of-scope | What is the calorie count of a paneer roll? | 0.1022 |
| out-of-scope | Do you offer a student discount on orders? | 0.3261 |
| out-of-scope | What is the capital of France? | 0.1180 |
| out-of-scope | Who won the cricket world cup in 2011? | 0.0653 |
| out-of-scope | How do I fix a flat bicycle tyre? | 0.1070 |
