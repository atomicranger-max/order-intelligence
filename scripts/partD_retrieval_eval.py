"""Part D tasks 3-4: compare four retrievers on the golden set; threshold-guardrail sweep.
Run: PYTHONPATH=. python scripts/partD_retrieval_eval.py"""
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from src.reporting import md_table
from src.retrieval import Retriever

np.random.seed(42)
os.makedirs("reports/partD_sections", exist_ok=True)

# ---- the 8 out-of-scope questions (3+ near-domain, 3+ far-domain) ----
OOS = [
    {"question": "Do you deliver to London?", "type": "near-domain"},
    {"question": "Can I order groceries and vegetables from the app?", "type": "near-domain"},
    {"question": "How do I become a delivery rider for your company?", "type": "near-domain"},
    {"question": "What is the calorie count of a paneer roll?", "type": "near-domain"},
    {"question": "Do you offer a student discount on orders?", "type": "near-domain"},
    {"question": "What is the capital of France?", "type": "far-domain"},
    {"question": "Who won the cricket world cup in 2011?", "type": "far-domain"},
    {"question": "How do I fix a flat bicycle tyre?", "type": "far-domain"},
]
json.dump(OOS, open("data/oos_questions.json", "w"), indent=1)

golden = json.load(open("data/golden_set.json"))
ret = Retriever()
print("Embedder:", ret.emb.kind, "| cross-encoder available:", end=" ")

# ---- task 3: rank of the expected document for each retriever ----
rank_rows, ranks = [], {"dense": [], "bm25": [], "hybrid": [], "rerank": []}
for g in golden:
    q, exp = g["question"], g["expected_doc_id"]
    lists = {"dense": [i for i, _ in ret.dense(q, 10)], "bm25": [i for i, _ in ret.bm25_rank(q, 10)],
             "hybrid": [i for i, _ in ret.hybrid(q, 10)], "rerank": [i for i, _ in ret.rerank(q, 10)]}
    row = {"question": q[:60], "expected": exp}
    for name, lst in lists.items():
        r = lst.index(exp) + 1 if exp in lst else None
        ranks[name].append(r)
        row[name] = r if r else "miss"
    rank_rows.append(row)
print(ret.ce_available)
rank_tbl = pd.DataFrame(rank_rows).rename(columns={"dense": "(a) dense", "bm25": "(b) BM25", "hybrid": "(c) hybrid RRF",
                                                   "rerank": "(d) hybrid + cross-encoder"})


def hit3(rs): return float(np.mean([1.0 if r and r <= 3 else 0.0 for r in rs]))
def mrr(rs): return float(np.mean([1.0 / r if r else 0.0 for r in rs]))


metric_tbl = pd.DataFrame([[n, hit3(ranks[k]), mrr(ranks[k])] for n, k in
                           [("(a) dense", "dense"), ("(b) BM25", "bm25"), ("(c) hybrid RRF (k=60)", "hybrid"),
                            ("(d) hybrid + cross-encoder", "rerank")]], columns=["retriever", "Hit Rate@3", "MRR"])
print(rank_tbl.to_string(index=False))
print(metric_tbl.to_string(index=False))
best_key = max(ranks, key=lambda k: (mrr(ranks[k]), hit3(ranks[k])))
best_name = {"dense": "dense", "bm25": "BM25", "hybrid": "hybrid", "rerank": "hybrid + cross-encoder"}[best_key]
print("Best retriever by MRR:", best_name)

# failure candidates: expected doc outside the top 3 for any retriever
fail = []
for i, g in enumerate(golden):
    for k in ranks:
        r = ranks[k][i]
        if r is None or r > 3:
            fail.append(f"- Q{i + 1} \"{g['question']}\" (expected {g['expected_doc_id']}): {k} rank = {r if r else 'miss'}")
fail_txt = "\n".join(fail) if fail else "(no retriever placed an expected document outside the top 3: take the two lowest-ranked questions)"

# ---- task 4: threshold guardrail sweep (top dense cosine similarity) ----
g_sims = np.array([ret.top_similarity(g["question"]) for g in golden])
o_sims = np.array([ret.top_similarity(o["question"]) for o in OOS])
sweep = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    ans = float((g_sims >= t).mean())
    ref = float((o_sims < t).mean())
    comb = ((g_sims >= t).sum() + (o_sims < t).sum()) / (len(golden) + len(OOS))
    sweep.append([t, ans, ref, float(comb)])
sweep_tbl = pd.DataFrame(sweep, columns=["threshold", "golden answered", "out-of-scope refused", "combined correct-behaviour rate"])
best_row = sweep_tbl.loc[sweep_tbl["combined correct-behaviour rate"].idxmax()]   # first max = lowest threshold on ties
THR = float(best_row["threshold"])
json.dump({"threshold": THR, "refusal": "I don't have information about that. Please contact support."},
          open("models/guard_threshold.json", "w"))
print(sweep_tbl.to_string(index=False))
print(f"Chosen similarity threshold = {THR}")
sim_tbl = pd.DataFrame({"set": ["golden"] * len(golden) + ["out-of-scope"] * len(OOS),
                        "question": [g["question"][:55] for g in golden] + [o["question"][:55] for o in OOS],
                        "top similarity": np.concatenate([g_sims, o_sims])})

R = ["## 3. Retrieval strategies and measurement", "",
     f"Retrievers over the 18 indexed strings (`<doc_id>: <text>`): (a) dense cosine ({ret.emb.kind}); (b) BM25 over tokens from "
     "`re.findall(r'[a-z0-9]+', text.lower())` (positive scores only); (c) hybrid = reciprocal rank fusion of the two top-10 lists with "
     f"k = 60; (d) hybrid top 10 re-ordered by cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` "
     f"(available: {ret.ce_available}; if False, row (d) equals row (c)). Rank of `expected_doc_id` in the top 10 (miss = absent):", "",
     md_table(rank_tbl), "", md_table(metric_tbl), "",
     f"Best retriever by MRR: **{best_name}** (used by `answer()`).", "",
     "### Failure analyses (write at least two in your own words)", "",
     "Expected documents outside the top 3, from the rank table:", "", fail_txt, "",
     "(For each case say: vocabulary mismatch (the question uses different words than the policy) or missing exact term (an identifier "
     "like ZPOL-GC-04 or ZF-330 that only keyword matching finds), and which retriever fixes it. A case no retriever fixes is a valid "
     "finding: then name the fix, e.g. query rewriting or an alias list.)", "",
     "## 4. Grounded answers and the similarity-threshold guardrail", "",
     "`data/oos_questions.json` holds 8 questions the corpus cannot answer (5 near-domain, 3 far-domain). If the top dense cosine "
     "similarity is below the threshold the system returns exactly `I don't have information about that. Please contact support.` "
     "without generating.", "", md_table(sweep_tbl), "",
     f"Chosen threshold: **{THR}** (highest combined rate; ties go to the lower threshold).", "",
     "(Explain in your own words why a threshold that is too high is harmful - it refuses answerable questions - and one that is too low "
     "is harmful - it lets unanswerable questions through to be answered from irrelevant text.)", "",
     "Top similarity per question:", "", md_table(sim_tbl), ""]
open("reports/partD_sections/03_retrieval.md", "w").write("\n".join(R))
print("Wrote reports/partD_sections/03_retrieval.md")