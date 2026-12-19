"""Number provenance: every number in model-written narrative must trace to the
calculation record, the project inputs, or the contact list. This keeps the language
model from introducing an untraced flow, depth, time or elevation into the EAP."""

from __future__ import annotations

import re
from typing import Iterable

PHONE_RE = re.compile(r"(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
NUM_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+]?\d+(?:\.\d+)?")
SAFE_SMALL = set(range(0, 11))


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def untraced_numbers(text: str, known: Iterable[float], allow: Iterable[float] = ()) -> list[str]:
    known = [float(k) for k in known] + [float(a) for a in allow]
    text = PHONE_RE.sub(" ", text)
    text = re.sub(r"\b(?:Section|Step|Level|Appendix|Table|Figure|Class)\s+[\dIVX]+(?:\.\d+)*", " ", text, flags=re.I)
    text = re.sub(r"\b[A-Z]{1,4}-?\d+[A-Z]?\b", " ", text)  # ids like P-64, MD00046, HMR-51
    bad = []
    for m in NUM_RE.finditer(text):
        tok = m.group(0)
        v = float(tok.replace(",", ""))
        if v in SAFE_SMALL or (1900 <= v <= 2100 and float(v).is_integer()):
            continue
        dec = _decimals(tok)
        tol = max(0.5 * 10 ** (-dec), 0.005 * abs(v))
        if any(abs(v - k) <= tol for k in known):
            continue
        # allow rounding of large values to 2-3 significant figures (e.g. 25,000 for 24,870)
        if abs(v) >= 100 and any(k and abs(v - k) / abs(k) <= 0.02 for k in known):
            continue
        bad.append(tok)
    return bad
