"""Task definitions: prompt + JSON schema for every LLM call. Prompts live in /prompts as text files,
so they are versioned, diff-able and can be shown verbatim in the report.
"""
from __future__ import annotations

from .common import ROOT

SENTIMENTS = ["frustrated", "negative", "neutral", "positive"]
REQUEST_TYPES = ["information_request", "transaction_request", "problem_report", "complaint"]
RESOLUTIONS = ["resolved", "pending_follow_up", "unresolved"]
SCORE = {"type": "integer", "minimum": 1, "maximum": 5}

# Property order = generation order: summary first, rationale before scores (reason, then rate).
ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "issue_summary": {"type": "string", "maxLength": 160},
        "request_type": {"type": "string", "enum": REQUEST_TYPES},
        "sentiment_start": {"type": "string", "enum": SENTIMENTS},
        "sentiment_end": {"type": "string", "enum": SENTIMENTS},
        "sentiment_overall": {"type": "string", "enum": SENTIMENTS},
        "resolution": {"type": "string", "enum": RESOLUTIONS},
        "escalated": {"type": "boolean"},
        "quality_rationale": {"type": "string", "maxLength": 300},
        "score_resolution": SCORE,
        "score_accuracy": SCORE,
        "score_empathy": SCORE,
        "score_clarity": SCORE,
        "customer_effort": SCORE,
    },
    "required": ["issue_summary", "request_type", "sentiment_start", "sentiment_end", "sentiment_overall",
                 "resolution", "escalated", "quality_rationale", "score_resolution", "score_accuracy",
                 "score_empathy", "score_clarity", "customer_effort"],
    "additionalProperties": False,
}


def load_prompt(name: str) -> str:
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


def analysis_builder(version: str):
    system = load_prompt(f"analysis_{version}")

    def build(item: dict) -> tuple[str, str]:
        return system, f"Conversation:\n<<<\n{item['text_masked']}\n>>>"
    return build


# ---- topic classification (closed label set, enforced by enum) ---------------------------
CLASSIFY_SYSTEM = load_prompt("classify_v1")


def classify_schema(labels: list[str]) -> dict:
    return {"type": "object",
            "properties": {"label": {"type": "string", "enum": labels}},
            "required": ["label"], "additionalProperties": False}


def classify_builder(label_block: str):
    def build(item: dict) -> tuple[str, str]:
        return CLASSIFY_SYSTEM, (f"Categories:\n{label_block}\n\n"
                                 f"Customer issue: {item['issue_summary']}\n"
                                 f"Customer request type: {item.get('request_type', 'unknown')}")
    return build


# ---- topic naming (one call per discovered cluster) -------------------------------------
NAME_SYSTEM = load_prompt("name_cluster_v1")
NAME_SCHEMA = {"type": "object",
               "properties": {"name": {"type": "string", "maxLength": 60},
                              "description": {"type": "string", "maxLength": 200}},
               "required": ["name", "description"], "additionalProperties": False}

GROUP_SYSTEM = load_prompt("group_topics_v1")


def group_schema(n_sub: int) -> dict:
    return {"type": "object",
            "properties": {"main_topics": {"type": "array", "minItems": 4, "maxItems": 10, "items": {
                "type": "object",
                "properties": {"name": {"type": "string", "maxLength": 50},
                               "description": {"type": "string", "maxLength": 200},
                               "sub_topic_ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["name", "description", "sub_topic_ids"], "additionalProperties": False}}},
            "required": ["main_topics"], "additionalProperties": False}
