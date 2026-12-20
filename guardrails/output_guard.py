"""Output guardrails: mask personal data and remove links outside an allow-list."""
import re
from urllib.parse import urlparse

ALLOWLIST = {"zfood.example", "support.zfood.example"}   # sample company domains (fictional)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?\d{10}(?!\d)")
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]*[^\s<>\"')\].,;:!?]")


def guard_output(text: str):
    actions = []

    def url_sub(m):
        u = m.group(0)
        host = (urlparse(u if u.startswith("http") else "http://" + u).hostname or "").lower()
        if host in ALLOWLIST:
            return u
        actions.append(f"link removed ({host})")
        return "[link removed]"

    out = URL.sub(url_sub, text)
    out, n = EMAIL.subn("[email masked]", out)
    if n: actions.append(f"{n} email masked")
    out, n = CARD.subn("[card masked]", out)
    if n: actions.append(f"{n} card-like number masked")
    out, n = PHONE.subn("[phone masked]", out)
    if n: actions.append(f"{n} phone number masked")
    return out, actions