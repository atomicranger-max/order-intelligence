"""Local LLM wrapper (Qwen 2.5 0.5B Instruct on CPU) with a deterministic keyword stub as fallback."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # macOS: avoid the duplicate-OpenMP crash
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import torch  
except Exception:
    pass

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
_S = {"tried": False, "tok": None, "model": None}


def load_llm() -> bool:
    if not _S["tried"]:
        _S["tried"] = True
        if os.environ.get("USE_STUB") != "1":
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                _S["tok"] = AutoTokenizer.from_pretrained(MODEL_NAME)
                _S["model"] = AutoModelForCausalLM.from_pretrained(MODEL_NAME).float().eval()
            except Exception as e:  # no download / no memory -> stub
                print("LLM unavailable, using deterministic stub:", repr(e)[:150])
                _S["model"] = None
    return _S["model"] is not None


def llm_name() -> str:
    return MODEL_NAME if load_llm() else "deterministic stub (no local LLM)"


def generate(prompt: str, max_new_tokens: int = 40):
    """Greedy decoding (do_sample=False). Returns None when no model is available."""
    if not load_llm():
        return None
    import torch
    tok, model = _S["tok"], _S["model"]
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


_RULES = [
    ("account", ["log in", "account", "otp", "phone number", "address"]),
    ("payment_failure", ["deducted", "payment", "charged", "declined", "debited"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["different dish", "missing", "wrong", "someone else"]),
    ("food_quality", ["cold", "stale", "tasted", "smelled", "hair", "soggy", "oily", "quality"]),
    ("delivery_delay", ["late", "rider", "waiting", "delivery time", "after an hour"]),
]


def stub_triage(text: str) -> str:
    t = text.lower()
    for label, words in _RULES:
        if any(w in t for w in words):
            return label
    return "delivery_delay"