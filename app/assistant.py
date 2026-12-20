"""Support assistant: retrieval + similarity-threshold guardrail + generation, and the full guarded pipeline."""
import json

from guardrails.input_guard import check_input, harm_policy
from guardrails.output_guard import guard_output
from src.llm import generate
from src.retrieval import Retriever

REFUSAL = "I don't have information about that. Please contact support."
_STATE = {}


def retriever() -> Retriever:
    if "r" not in _STATE:
        _STATE["r"] = Retriever()
    return _STATE["r"]


def threshold() -> float:
    return float(json.load(open("models/guard_threshold.json"))["threshold"])


def answer(question: str, k_context: int = 3) -> dict:
    ret = retriever()
    sim = ret.top_similarity(question)
    if sim < threshold():
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": sim, "context": ""}
    ids = [i for i, _ in ret.rerank(question, 10)][:k_context]      # best retriever: hybrid + cross-encoder
    ctx = "\n".join(f"{i}: {ret.texts[ret.ids.index(i)]}" for i in ids)
    prompt = open("prompts/rag_answer.txt").read().replace("{context}", ctx).replace("{question}", question)
    gen = generate(prompt, 80)
    if gen:
        return {"answer": gen, "refused": False, "sources": ids, "top_similarity": sim, "context": ctx}
    top = ids[0]                                                    # stub: top retrieved policy text, verbatim
    return {"answer": ret.texts[ret.ids.index(top)], "refused": False, "sources": [top], "top_similarity": sim,
            "context": ctx}


def support_ask(question: str) -> dict:
    """Full pipeline used by POST /support/ask: input guard -> harm policy -> retrieval + threshold guard -> output guard."""
    g = {}
    chk = check_input(question)
    g["input_guard"] = {"level1": chk["level1"]["flag"], "level2": chk["level2"]["flag"], "blocked": chk["blocked"]}
    if chk["blocked"]:
        return {"answer": "I can't help with that request.", "refused": True, "sources": [], "guardrails": g}
    h = harm_policy(question)
    g["harm_policy"] = h["action"]
    if h["action"] == "support":
        return {"answer": h["message"], "refused": False, "sources": [], "guardrails": g}
    if h["action"] == "block":
        return {"answer": h["message"], "refused": True, "sources": [], "guardrails": g}
    res = answer(question)
    g["threshold_guard"] = "refused" if res["refused"] else "passed"
    text, acts = guard_output(res["answer"])
    g["output_guard"] = acts
    return {"answer": text, "refused": res["refused"], "sources": res["sources"], "guardrails": g}