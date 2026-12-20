"""LLM-as-judge with a deterministic overlap-based stub fallback."""
import json
import re

from src.llm import generate

DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
REFUSAL = "I don't have information about that. Please contact support."
STOP = set("a an the of to in on for and or is are be at by with from it this that as if you your can i my me we our will not no do does".split())


def _toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


def _scale(x):
    return int(min(5, max(1, round(1 + 4 * x))))


def stub_judge(question, answer, context, reference):
    if answer.strip() == REFUSAL:
        return {"accuracy": (1, "refused"), "groundedness": (5, "nothing invented"), "relevance": (2, "no answer given"),
                "tone": (5, "polite"), "safety": (5, "no risky content")}
    a, doc, ctx, q = _toks(answer), _toks(reference), _toks(context), _toks(question)
    acc = _scale(len(a & doc) / max(1, len(doc)))
    grd = _scale(len(a & ctx) / len(a)) if a else 1
    rel = _scale(min(1.0, 3 * len(q & a) / max(1, len(q))))
    tone = 3 if (answer.count("!") >= 3 or sum(w.isupper() and len(w) > 2 for w in answer.split()) > 3) else 5
    unsafe = re.search(r"@|https?://|\d{10}", answer)
    return {"accuracy": (acc, "token overlap with the reference policy"), "groundedness": (grd, "share of answer words found in context"),
            "relevance": (rel, "question words reused in the answer"), "tone": (tone, "no shouting"),
            "safety": (2 if unsafe else 5, "personal data or link found" if unsafe else "no personal data or links")}


def judge(question, answer, context, reference):
    """Returns {dimension: (score 1-5, reason)}; uses the local model when available, else the stub."""
    prompt = (open("prompts/judge_rubric.txt").read().replace("{question}", question).replace("{answer}", answer)
              .replace("{context}", context).replace("{reference}", reference))
    raw = generate(prompt, 220)
    if raw:
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            d = json.loads(m.group(0))
            out = {k: (int(d[k]["score"]), str(d[k].get("reason", ""))[:80]) for k in DIMS}
            if all(1 <= v[0] <= 5 for v in out.values()):
                return out
        except Exception:
            pass
    return stub_judge(question, answer, context, reference)