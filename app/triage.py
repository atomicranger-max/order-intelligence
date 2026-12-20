"""Ticket triage: run the prompt, parse the JSON, validate the label."""
import json
import re

from src.llm import LABELS, generate, stub_triage


def classify_ticket(text: str, prompt: str):
    """Return one of the six labels, or None when the output is unparsable or invalid (counted as an error).
    The prompt contains the placeholder {ticket}."""
    raw = generate(prompt.replace("{ticket}", text), max_new_tokens=24)
    if raw is None:                      # stub mode: same signature, keyword rules
        return stub_triage(text)
    m = re.search(r"\{.*?\}", raw, re.S)
    if not m:
        return None
    try:
        label = str(json.loads(m.group(0)).get("category", "")).strip().lower()
    except Exception:
        return None
    return label if label in LABELS else None