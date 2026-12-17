"""PII masking, applied BEFORE any model sees the text.

Even with a local model, outputs, logs and slide examples get shared. In a bank,
masking first is the default. Patterns cover this dataset plus Mongolian identifiers
(civil register number) so the same code is ready for the bank's real data.
Order matters: longer / more specific patterns first.
Known limitation: names are masked only in self-introductions ("my name is X");
full NER-based name masking is listed as future work.
"""
from __future__ import annotations

import re

DATE_RE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$")


CONTEXT_TAGS = [("ACCOUNT_NO", ("account", "ifsc", "iban")), ("CARD", ("card",)),
                ("PHONE", ("phone", "mobile", "contact", "call", "number is")),
                ("ORDER_ID", ("order", "tracking", "reference", "ticket", "isbn", "invoice"))]


def _number(m: re.Match) -> str:
    """Tag a bare number by the words just before it (context-aware), else [NUMBER]."""
    s = m.group(0)
    if sum(c.isdigit() for c in s) < 7 or DATE_RE.match(s.strip()):
        return s
    ctx = m.string[max(0, m.start() - 40):m.start()].lower()
    for tag, keys in CONTEXT_TAGS[:2] + CONTEXT_TAGS[3:] + CONTEXT_TAGS[2:3]:
        if any(k in ctx for k in keys):
            return f"[{tag}]"
    return "[NUMBER]"


PATTERNS: list[tuple[str, re.Pattern, object]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    ("CARD", re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"), "[CARD]"),
    ("MN_REGISTER", re.compile(r"\b[А-ЯЁӨҮ]{2}\d{8}\b"), "[MN_REGISTER]"),   # Mongolian civil register no.
    ("ORDER_ID", re.compile(r"#?\b[A-Z]{2,3}-?\d{5,}\b|#\d{5,}\b"), "[ORDER_ID]"),
    ("NUMBER", re.compile(r"(?<!\w)#?\+?\d[\d\-\s().]{5,}\d(?!\w)"), _number),
    ("NAME", re.compile(r"\b((?:[Mm]y name is|[Tt]his is) )[A-Z][a-z]{2,}\b(?: [A-Z][a-z]{2,}\b)?"), r"\1[NAME]"),
]


def mask(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for tag, pat, repl in PATTERNS:
        new = pat.sub(repl, text)
        text = new
    for tag in re.findall(r"\[([A-Z_]+)\]", text):
        counts[tag] = counts.get(tag, 0) + 1
    return text, counts
