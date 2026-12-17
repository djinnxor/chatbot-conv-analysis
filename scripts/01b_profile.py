"""Stage 1 (extended data understanding): how synthetic / formulaic is the data, and what do the
original labels look like? No LLM. The label distribution is DESCRIPTIVE ONLY (it explains the
evaluation numbers, e.g. why macro-F1 is hard with 27 'positive' cases); it never feeds the pipeline.
Run:  python scripts/01b_profile.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir  # noqa: E402
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TEMPLATES = {
    "“Is there anything else…”": r"is there anything else",
    "“Thank you for calling/contacting BrownBox”": r"thank you for (?:calling|contacting) brownbox",
    "“Have a great/nice day”": r"have a (?:great|nice|wonderful) day",
    "“Sorry to hear…”": r"sorry to hear",
    "“Let me check…”": r"let me check",
}
LEXICON = {"frustration words": r"frustrat|unacceptable|ridiculous|angry|annoy|fed up|terrible|worst",
           "disappointment words": r"disappoint|unhappy|not happy|upset|worried|concern",
           "urgency words": r"urgent|asap|as soon as possible|immediately|right away",
           "positive / polite words": r"great|perfect|awesome|appreciate|helpful|excellent|wonderful"}


CARD_RE = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b|card number is \d")
EXPIRY_CVV_RE = re.compile(r"(?:expir\w*(?: date)?(?: is)? \d{1,2}/\d{2,4})|(?:cvv|security code)\D{0,15}\d{3,4}", re.I)
BANK_RE = re.compile(r"\b(?:bank|ifsc|iban)\b", re.I)
LONG_NUM_RE = re.compile(r"\d[\d -]{5,}\d")


def financial_disclosures(raw: str) -> dict:
    """Verified rule: look only at CUSTOMER lines; a bank account needs a bank word AND a long number in the
    same line. (The masking tags use a looser 40-character context, which mislabels some phone and
    shop-account numbers as bank accounts; these flags were checked by reading every match.)"""
    lines = [l for l in raw.split("\n") if l.strip().lower().startswith("customer")]
    return {"card_number": int(any(CARD_RE.search(l) for l in lines)),
            "card_expiry_or_cvv": int(any(EXPIRY_CVV_RE.search(l) for l in lines)),
            # "power bank" is a product in this dataset, not a bank
            "bank_account_number": int(any(BANK_RE.search(re.sub(r"power ?banks?", "", l, flags=re.I)) and LONG_NUM_RE.search(l)
                                           for l in lines))}


def main() -> None:
    cfg = load_config()
    d = pd.read_parquet(out_dir(cfg, "clean") / "conversations.parquet")
    raw, P = d["conversation"], {}
    # 1. synthetic artefacts: "personal" values repeat across unrelated conversations
    emails = Counter(e.lower() for t in raw for e in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", t))
    orders = Counter(o for t in raw for o in re.findall(r"\b[A-Z]{2}\d{6,}\b", t))
    names = Counter(n for t in raw for n in re.findall(r"(?:[Mm]y name is|[Tt]his is) ([A-Z][a-z]+)", t))
    P["synthetic_evidence"] = {
        "unique_emails": len(emails), "email_mentions": sum(emails.values()), "top_emails": emails.most_common(3),
        "unique_order_ids": len(orders), "order_mentions": sum(orders.values()), "top_order_ids": orders.most_common(3),
        "unique_intro_names": len(names), "top_names": names.most_common(5)}
    # 2. formulaic scripts
    P["template_phrase_share"] = {k: round(float(raw.str.contains(v, case=False, regex=True).mean()), 3) for k, v in TEMPLATES.items()}
    last = raw.map(lambda t: [l for l in t.split("\n") if l.strip()][-1].split(":")[0].strip())
    P["last_speaker"] = last.value_counts(normalize=True).round(3).head(3).to_dict()
    # 3. near-duplicates (template reuse vs distinct content)
    X = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit_transform(d["text_masked"])
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0)
    P["near_duplicates"] = {"pairs_cosine_gt_0.9": int((S > 0.9).sum() / 2), "median_max_similarity": round(float(np.median(S.max(1))), 3)}
    # 4. customer language (rule-based lexicon, customer turns only)
    cust = d["text_masked"].map(lambda t: " ".join(l[9:] for l in t.split("\n") if l.startswith("Customer:")))
    P["customer_lexicon_share"] = {k: round(float(cust.str.contains(v, case=False, regex=True).mean()), 3) for k, v in LEXICON.items()}
    P["words_per_turn_median"] = {"customer": round(float((d.words_customer / d.n_customer_turns).median()), 1),
                                  "staff": round(float((d.words_staff / d.n_staff_turns).median()), 1)}
    # 4b. financial data spoken by customers (compliance signal)
    fin = pd.DataFrame([financial_disclosures(t) for t in raw], index=d.index)
    fin.insert(0, "conv_id", d["conv_id"].values)
    fin.to_parquet(out_dir(cfg, "eda") / "financial_disclosure.parquet", index=False)
    P["financial_disclosure"] = {c: int(fin[c].sum()) for c in ["card_number", "card_expiry_or_cvv", "bank_account_number"]}
    P["financial_disclosure_ids"] = {c: fin.loc[fin[c] == 1, "conv_id"].tolist() for c in ["card_number", "card_expiry_or_cvv", "bank_account_number"]}
    # 5. original label distribution (descriptive only)
    lab_p = out_dir(cfg, "clean") / "labels.parquet"
    if lab_p.exists():
        lab = pd.read_parquet(lab_p)
        P["label_distribution"] = {c: lab[c].value_counts().to_dict() for c in
                                   ["customer_sentiment", "issue_area", "issue_complexity", "agent_experience_level", "product_category"]}
        P["label_granularity"] = {"issue_category": int(lab["issue_category"].nunique()),
                                  "issue_sub_category": int(lab["issue_sub_category"].nunique()),
                                  "median_conv_per_sub_category": float(lab["issue_sub_category"].value_counts().median())}
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.2), gridspec_kw={"wspace": 0.85})
        for ax, col, title in [(axes[0], "customer_sentiment", "Original sentiment labels"),
                               (axes[1], "issue_area", "Original issue areas"),
                               (axes[2], "agent_experience_level", "Agent experience (label)")]:
            vc = lab[col].value_counts()
            if col == "customer_sentiment":
                vc = vc.reindex([s for s in viz.SENTIMENT_ORDER if s in vc.index])
                cols = [viz.SENTIMENT_COLORS[s] for s in vc.index]
            else:
                cols = viz.SERIES[0]
            ax.barh(range(len(vc)), vc.values, color=cols, height=0.65)
            ax.set_yticks(range(len(vc)), vc.index)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            for i, v in enumerate(vc.values):
                ax.text(v + vc.max() * 0.01, i, f"{v} ({v / vc.sum():.0%})", va="center", fontsize=8, color=viz.TEXT2)
            ax.set_title(title)
        viz.save(fig, out_dir(cfg, "eda") / "05_label_distribution.png")
    # chart: formulaic script vs customer language
    fig, ax = plt.subplots(figsize=(8, 3.4))
    items = list(P["template_phrase_share"].items()) + [(f"Customer uses {k}", v) for k, v in P["customer_lexicon_share"].items()]
    cols = [viz.SERIES[6]] * len(TEMPLATES) + [viz.SERIES[1]] * len(LEXICON)
    ax.barh(range(len(items)), [v for _, v in items], color=cols, height=0.65)
    ax.set_yticks(range(len(items)), [k for k, _ in items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8, color=viz.TEXT2)
    ax.set_title("Scripted staff phrases (purple) vs customer language (orange): share of conversations")
    viz.save(fig, out_dir(cfg, "eda") / "06_script_vs_customer_language.png")
    (out_dir(cfg, "eda") / "data_profile.json").write_text(json.dumps(P, indent=2, ensure_ascii=False, default=str))
    log.info("profile: %s", json.dumps(P["synthetic_evidence"], default=str)[:300])


if __name__ == "__main__":
    main()
