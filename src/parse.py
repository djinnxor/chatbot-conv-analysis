"""Stage 1/3: turn a raw transcript string into structured turns.

The raw file has ONE column: the whole conversation as text, e.g.

    Agent: Thank you for calling BrownBox ...
    Customer: Hi, I ...
    (Customer puts the agent on hold)
    Supervisor: ...

Rules (decided from EDA, see notebooks/report):
  * A line "<Role>: text" starts a new turn. A role must look like a speaker label
    (letters/spaces, <= 40 chars) AND either be a known role or contain a staff keyword.
    This stops "Note: ..." style lines from being read as speakers.
  * A line wrapped in (...) or [...] is a non-verbal EVENT (hold, pause, transfer, typing).
  * Any other line is a continuation of the previous turn.
Roles are normalised to: customer | agent | staff_other (supervisor, specialist, other team).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SPEAKER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z .&'-]{0,40}?)\s*:\s*(.*)$")
EVENT_RE = re.compile(r"^\s*[\(\[](.+?)[\)\]]\s*$")
STAFF_KEYWORDS = ("agent", "team", "supervisor", "manager", "specialist", "representative",
                  "member", "executive", "technician", "department", "support", "staff", "rep")
CUSTOMER_LABELS = {"customer", "client", "caller", "user"}
PRIMARY_AGENT_LABELS = {"agent", "junior agent"}


def normalise_role(label: str) -> str | None:
    l = label.strip().lower()
    if l in CUSTOMER_LABELS:
        return "customer"
    if l in PRIMARY_AGENT_LABELS:
        return "agent"
    if any(k in l for k in STAFF_KEYWORDS):
        return "staff_other"
    return None  # not a speaker label


@dataclass
class Turn:
    role: str            # customer | agent | staff_other
    label: str           # original speaker label, e.g. "Senior Agent"
    text: str


@dataclass
class Parsed:
    turns: list[Turn] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    unparsed_lines: int = 0


def parse_conversation(raw: str) -> Parsed:
    p = Parsed()
    for line in str(raw).splitlines():
        if not line.strip():
            continue
        ev = EVENT_RE.match(line)
        if ev:
            p.events.append(ev.group(1).strip())
            continue
        m = SPEAKER_RE.match(line)
        role = normalise_role(m.group(1)) if m else None
        if m and role:
            p.turns.append(Turn(role=role, label=m.group(1).strip(), text=m.group(2).strip()))
        elif p.turns:
            p.turns[-1].text += " " + line.strip()      # wrapped line
        else:
            p.unparsed_lines += 1
    # inline events inside a turn, e.g. "Sure. (pause) Let me check."
    for t in p.turns:
        for inline in re.findall(r"[\(\[]([^\)\]]*\s[^\)\]]*)[\)\]]", t.text):  # multi-word only
            p.events.append(inline.strip())
    return p


def to_prompt_text(p: Parsed) -> str:
    """Compact, consistently formatted transcript for the LLM (events kept, they carry signal)."""
    names = {"customer": "Customer", "agent": "Agent"}
    lines = []
    for t in p.turns:
        who = names.get(t.role, f"Staff ({t.label})")
        lines.append(f"{who}: {t.text}")
    return "\n".join(lines)
