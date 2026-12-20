"""Part D task 1: prompt-engineered ticket triage. Run: PYTHONPATH=. python scripts/partD_triage.py"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: F401  (import torch before sklearn on macOS)
import random

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.triage import classify_ticket
from src.llm import LABELS, llm_name
from src.reporting import md_table

random.seed(42)
np.random.seed(42)
os.makedirs("prompts", exist_ok=True)
os.makedirs("reports/partD_sections", exist_ok=True)

tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
assert len(sample) == 100
eval_texts = set(sample["text"])

# six worked examples (one per category) chosen from texts that are NOT in the evaluation sample (text comparison)
rng = random.Random(42)
examples = []
for c in LABELS:
    pool = sorted(set(tickets.loc[tickets["category"] == c, "text"]) - eval_texts)
    assert len(pool) >= 11, f"only {len(pool)} unused texts for {c}"
    examples.append((rng.choice(pool), c))
rng.shuffle(examples)
assert not any(t in eval_texts for t, _ in examples), "few-shot example text occurs in the evaluation sample"
print("Few-shot examples are text-disjoint from the 100 evaluation tickets (asserted).")

HEAD = ("You are a customer-support ticket triage assistant for a food-delivery platform.\n"
        "Task: read the customer ticket and assign it to exactly one category.\n"
        "Allowed labels: " + ", ".join(LABELS) + "\n"
        "Constraints:\n- Choose exactly one label from the allowed list.\n- Do not explain your answer.\n"
        "- Output only valid JSON and nothing else.\n"
        'Output format: {"category": "<label>"}\n')
zero = HEAD + "\nTicket: {ticket}\nAnswer:"
few = (HEAD + "\nExamples:\n" + "\n".join(f'Ticket: {t}\nAnswer: {{"category": "{c}"}}\n' for t, c in examples)
       + "\nNow classify this ticket.\nTicket: {ticket}\nAnswer:")
open("prompts/triage_zero_shot.txt", "w").write(zero)
open("prompts/triage_few_shot.txt", "w").write(few)

R = ["## 1. Prompt-engineered ticket triage", "",
     f"Model: **{llm_name()}** (greedy decoding, `do_sample=False`). Evaluation set: `tickets.sample(100, random_state=42)` "
     "(exactly 100 tickets). Few-shot example texts were asserted to be absent from the evaluation sample by comparing text strings.", ""]
results = {}
for name, path in [("zero-shot", "prompts/triage_zero_shot.txt"), ("few-shot", "prompts/triage_few_shot.txt")]:
    prompt = open(path).read()
    preds = []
    for i, t in enumerate(sample["text"], 1):
        preds.append(classify_ticket(t, prompt))
        if i % 25 == 0:
            print(f"  {name}: {i}/100")
    pred = [p if p else "INVALID" for p in preds]
    y = sample["category"].tolist()
    acc = float(np.mean([a == b for a, b in zip(y, pred)]))
    inv = float(np.mean([p == "INVALID" for p in pred]))
    pr, rc, _, sup = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    results[name] = acc
    print(f"{name}: accuracy {acc:.3f}, invalid-output rate {inv:.3f}")
    R += [f"### {name} prompt (`{path}`)", "",
          f"Accuracy **{acc:.3f}**; invalid-output rate **{inv:.3f}** (unparsable or invalid labels count as errors).", "",
          md_table(pd.DataFrame({"category": LABELS, "precision": pr, "recall": rc, "support": sup})), "",
          "Confusion matrix (rows = true, columns = predicted; invalid outputs are not in the matrix):", "",
          md_table(pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS]), index=True), ""]
R += ["### What the few-shot examples changed", "",
      f"(Write one paragraph in your own words. Zero-shot accuracy {results['zero-shot']:.3f}, few-shot {results['few-shot']:.3f}. "
      "Look at which classes' precision/recall moved and at the invalid-output rate. If you ran the stub, say that the stub ignores the "
      "prompt text, so the two prompts score the same.)", ""]
open("reports/partD_sections/01_triage.md", "w").write("\n".join(R))
print("Wrote reports/partD_sections/01_triage.md")