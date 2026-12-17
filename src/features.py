"""Rule-based conversation metrics (no LLM). Cheap, deterministic, fully explainable.

These feed EDA, the Efficiency part of the score, and serve as a cross-check on LLM labels
(e.g. LLM 'escalated' vs. rule-based handoff detection).
"""
from __future__ import annotations

import re

from .parse import Parsed

HOLD_RE = re.compile(r"\bhold\b|\bplace you on\b|\bput you on\b|\bwait(?:ing)?\b|\bpause\b|\bmoment\b", re.I)
TRANSFER_RE = re.compile(r"\btransfer\w*\b|\bescalat\w*\b|\bconnect you\b|\bsupervisor\b|\bspecialist\b", re.I)
APOLOGY_RE = re.compile(r"\bsorry\b|\bapologi[sz]e\w*\b|\binconvenience\b", re.I)
ID_REQUEST_RE = re.compile(r"\border number\b|\bemail address\b|\baccount\b.*\b(details|information)\b", re.I)
FOLLOWUP_RE = re.compile(r"\bwithin \d+|\b\d+\s*(?:-|to)?\s*\d*\s*(?:business )?(?:days|hours)\b|\bfollow[- ]up\b|\bget back to you\b", re.I)
THANKS_RE = re.compile(r"\bthank(s| you)\b|\bappreciate\b", re.I)


def words(s: str) -> int:
    return len(s.split())


def conversation_features(p: Parsed) -> dict:
    cust = [t for t in p.turns if t.role == "customer"]
    staff = [t for t in p.turns if t.role != "customer"]
    staff_labels = {t.label.lower() for t in staff}
    cust_w = sum(words(t.text) for t in cust)
    staff_w = sum(words(t.text) for t in staff)
    staff_text = " ".join(t.text for t in staff)
    cust_text = " ".join(t.text for t in cust)
    hold_events = sum(1 for e in p.events if HOLD_RE.search(e))
    hold_mentions = len(HOLD_RE.findall(staff_text))
    return {
        "n_turns": len(p.turns),
        "n_customer_turns": len(cust),
        "n_staff_turns": len(staff),
        "words_total": cust_w + staff_w,
        "words_customer": cust_w,
        "words_staff": staff_w,
        "staff_talk_ratio": round(staff_w / max(1, cust_w + staff_w), 3),
        "first_speaker": p.turns[0].role if p.turns else None,
        "n_events": len(p.events),
        "n_hold_signals": hold_events + hold_mentions,
        "n_staff_roles": len(staff_labels),
        # handoff = a second distinct staff member joins (supervisor, specialist, other team)
        "handoff": int(len(staff_labels) >= 2),
        "transfer_mentions": len(TRANSFER_RE.findall(staff_text)),
        "apologies": len(APOLOGY_RE.findall(staff_text)),
        "id_requests": len(ID_REQUEST_RE.findall(staff_text)),
        "followup_promised": int(bool(FOLLOWUP_RE.search(staff_text))),
        "customer_questions": cust_text.count("?"),
        "customer_thanks": len(THANKS_RE.findall(cust_text)),
        "customer_last_turn_thanks": int(bool(cust and THANKS_RE.search(cust[-1].text))),
        "unparsed_lines": p.unparsed_lines,
    }
