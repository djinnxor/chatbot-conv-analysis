"""Stage 7: Conversation Insights & Analysis (CX, user behaviour, staff performance, priorities).

Produces:
  outputs/results/conversation_results.xlsx   per-conversation deliverable + topic summary sheets
  outputs/insights/*.png                      charts for the deck
  outputs/insights/facts.json                 every number quoted in the report, computed here
Impact logic: failed conversations = unresolved OR composite < 50 OR customer ends negative/frustrated.
  Priority of a topic = number of failed conversations it produces (volume x failure rate):
  this ranks what to fix first by how many customers it would actually help.
Automation suitability (sub-topic) = share of conversations that are information/transaction requests,
  resolved, without escalation, with low customer effort (<=2): repetitive, rule-based, low risk.
Run:  python scripts/07_insights.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir  # noqa: E402
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

NEG = ["frustrated", "negative"]


def topic_table(df: pd.DataFrame, key: str) -> pd.DataFrame:
    g = df.groupby(key)
    t = pd.DataFrame({
        "conversations": g.size(),
        "share": g.size() / len(df),
        "neg_start_rate": g["sentiment_start"].apply(lambda s: s.isin(NEG).mean()),
        "neg_end_rate": g["sentiment_end"].apply(lambda s: s.isin(NEG).mean()),
        "unresolved_rate": g["resolution"].apply(lambda s: (s == "unresolved").mean()),
        "pending_rate": g["resolution"].apply(lambda s: (s == "pending_follow_up").mean()),
        "escalation_rate": g["handoff"].mean(),
        "avg_customer_effort": g["customer_effort"].mean(),
        "avg_composite": g["composite"].mean(),
        "failure_rate": g["failed"].mean(),
        "failed_conversations": g["failed"].sum(),
    })
    auto = df.assign(_auto=(df["request_type"].isin(["information_request", "transaction_request"]) &
                            (df["resolution"] == "resolved") & (df["handoff"] == 0) & (df["customer_effort"] <= 2)))
    t["automation_suitability"] = auto.groupby(key)["_auto"].mean()
    return t.sort_values("failed_conversations", ascending=False).round(3)


def stacked_sentiment(ax, df, key, col, title, order):
    ct = pd.crosstab(df[key], df[col], normalize="index").reindex(index=order, columns=viz.SENTIMENT_ORDER, fill_value=0)
    left = np.zeros(len(ct))
    for s in viz.SENTIMENT_ORDER:
        ax.barh(range(len(ct)), ct[s], left=left, color=viz.SENTIMENT_COLORS[s], label=s, height=0.7,
                edgecolor="white", linewidth=1)
        left += ct[s].values
    ax.set_yticks(range(len(ct)), ct.index)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_title(title)


def main() -> None:
    cfg = load_config()
    d, rd = out_dir(cfg, "insights"), out_dir(cfg, "results")
    df = pd.read_parquet(out_dir(cfg, "scoring") / "scores.parquet")
    has_topics = "main_topic" in df and df["main_topic"].notna().any()
    facts = {"n_conversations": len(df)}

    # ---- sentiment -------------------------------------------------------------------
    for c in ["sentiment_start", "sentiment_end", "sentiment_overall"]:
        facts[c] = df[c].value_counts(normalize=True).reindex(viz.SENTIMENT_ORDER, fill_value=0).round(3).to_dict()
    neg_start = df["sentiment_start"].isin(NEG)
    facts["neg_start_share"] = round(neg_start.mean(), 3)
    facts["recovery_rate_of_neg_start"] = round(df.loc[neg_start, "recovered"].mean(), 3) if neg_start.any() else None
    facts["worsened_share"] = round((df["sentiment_shift"] < 0).mean(), 3)
    fig, ax = plt.subplots(figsize=(7, 2.4))
    rows = ["sentiment_start", "sentiment_overall", "sentiment_end"]
    left = np.zeros(3)
    for s in viz.SENTIMENT_ORDER:
        v = np.array([facts[r][s] for r in rows])
        ax.barh(range(3), v, left=left, color=viz.SENTIMENT_COLORS[s], label=s, height=0.65, edgecolor="white", linewidth=1)
        for i, (l, x) in enumerate(zip(left, v)):
            if x > 0.06:
                ax.text(l + x / 2, i, f"{x:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if s in ("frustrated", "positive") else viz.TEXT)
        left += v
    ax.set_yticks(range(3), ["Start", "Overall", "End"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    ax.set_xticks([])
    ax.set_title("Customer sentiment: start vs overall vs end")
    viz.save(fig, d / "01_sentiment_overview.png")

    # ---- outcomes, request types, behaviour -----------------------------------------
    facts["resolution"] = df["resolution"].value_counts(normalize=True).round(3).to_dict()
    facts["request_type"] = df["request_type"].value_counts(normalize=True).round(3).to_dict()
    facts["escalation_rate_rule"] = round(df["handoff"].mean(), 3)
    facts["escalation_rate_llm"] = round(df["escalated"].mean(), 3)
    facts["customer_opens_share"] = round((df["first_speaker"] == "customer").mean(), 3)
    facts["followup_promised_rate"] = round(df["followup_promised"].mean(), 3)
    fin_p = out_dir(cfg, "eda") / "financial_disclosure.parquet"
    if fin_p.exists():   # verified flags from 01b_profile.py (customer lines only, checked by reading matches)
        fin = pd.read_parquet(fin_p)
        facts["conversations_with_card_numbers"] = int(fin["card_number"].sum())
        facts["conversations_with_card_expiry_or_cvv"] = int(fin["card_expiry_or_cvv"].sum())
        facts["conversations_with_account_numbers"] = int(fin["bank_account_number"].sum())
    else:                # fallback: masking tags (heuristic, over-counts bank accounts)
        facts["conversations_with_card_numbers"] = int((df["pii_card"] > 0).sum())
        facts["conversations_with_account_numbers"] = int((df["pii_account"] > 0).sum())
    facts["composite_mean"] = round(df["composite"].mean(), 1)
    facts["bands"] = df["band"].value_counts(normalize=True).round(3).to_dict()
    facts["failed_share"] = round(df["failed"].mean(), 3)

    # behaviour: holds & handoffs vs end sentiment / score
    df["holds_bucket"] = pd.cut(df["n_hold_signals"], [-1, 0, 2, 4, 100], labels=["0", "1-2", "3-4", "5+"])
    hb = df.groupby("holds_bucket", observed=True).agg(n=("conv_id", "size"), neg_end=("sentiment_end", lambda s: s.isin(NEG).mean()),
                                                       composite=("composite", "mean"))
    facts["holds_vs_outcome"] = hb.round(3).to_dict(orient="index")
    eh = df.groupby("handoff").agg(n=("conv_id", "size"), neg_start=("sentiment_start", lambda s: s.isin(NEG).mean()),
                                   neg_end=("sentiment_end", lambda s: s.isin(NEG).mean()), composite=("composite", "mean"))
    facts["handoff_vs_outcome"] = eh.round(3).to_dict(orient="index")
    rt = df.groupby("request_type").agg(n=("conv_id", "size"), composite=("composite", "mean"),
                                        neg_end=("sentiment_end", lambda s: s.isin(NEG).mean()),
                                        unresolved=("resolution", lambda s: (s == "unresolved").mean()))
    facts["by_request_type"] = rt.round(3).to_dict(orient="index")

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"wspace": 0.55})
    axes[0].bar(hb.index.astype(str), hb["composite"], color=viz.SERIES[0], width=0.6)
    for i, (n, v) in enumerate(zip(hb["n"], hb["composite"])):
        axes[0].text(i, v + 0.5, f"{v:.0f}  (n={n})", ha="center", fontsize=8, color=viz.TEXT2)
    axes[0].set_title("Mean score by number of hold / wait signals")
    axes[0].set_xlabel("hold / wait signals in conversation")
    axes[0].grid(axis="x", visible=False)
    rts = rt.sort_values("composite")
    viz.barh(axes[1], [s.replace("_", " ") for s in rts.index], rts["composite"].round(1).tolist(), fmt="{:.1f}")
    axes[1].set_title("Mean score by request type")
    viz.save(fig, d / "02_behaviour.png")

    # ---- topics ----------------------------------------------------------------------
    sheets = {}
    if has_topics:
        mt, st = topic_table(df, "main_topic"), topic_table(df, "sub_topic")
        st["main_topic"] = df.groupby("sub_topic")["main_topic"].agg(lambda s: s.mode().iat[0])
        sheets = {"main_topics": mt, "sub_topics": st}
        facts["top_failure_subtopics"] = st.head(5)[["main_topic", "conversations", "failure_rate", "failed_conversations"]].round(3).to_dict(orient="index")
        facts["main_topic_share"] = mt["share"].round(3).to_dict()

        fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(mt) + 1.6))
        order = df.assign(_n=df["sentiment_start"].isin(NEG)).groupby("main_topic")["_n"].mean().sort_values().index
        stacked_sentiment(axes[0], df, "main_topic", "sentiment_start", "Customer sentiment at START by topic", order)
        stacked_sentiment(axes[1], df, "main_topic", "sentiment_end", "... and at END (same topic order)", order)
        axes[1].set_yticklabels([])
        axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8)
        viz.save(fig, d / "03_sentiment_by_topic.png")

        top = st[st["conversations"] >= 5].head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(top) + 1.2))
        ok = top["conversations"] - top["failed_conversations"]
        ax.barh(range(len(top)), top["failed_conversations"], color=viz.SERIES[7], height=0.65, label="failed")
        ax.barh(range(len(top)), ok, left=top["failed_conversations"], color="#d9d9d9", height=0.65, label="not failed")
        ax.set_yticks(range(len(top)), top.index, fontsize=8)
        for i, (f, r) in enumerate(zip(top["failed_conversations"], top["failure_rate"])):
            ax.text(f + 0.3, i, f"{int(f)} ({r:.0%})", va="center", fontsize=7, color=viz.TEXT)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("Fix-first list: sub-topics ranked by failed conversations")
        ax.set_xlabel("conversations")
        viz.save(fig, d / "04_priority_subtopics.png")

        cand = st[st["conversations"] >= 8]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.scatter(cand["conversations"], cand["automation_suitability"], s=40, color=viz.SERIES[0], alpha=0.85,
                   edgecolor="white", linewidth=1.5)
        xm, ym = cand["conversations"].median(), cand["automation_suitability"].median()
        ax.axvline(xm, color=viz.TEXT2, lw=0.7, ls=":"), ax.axhline(ym, color=viz.TEXT2, lw=0.7, ls=":")
        for name, r in cand.iterrows():
            if r["conversations"] >= xm or r["automation_suitability"] >= ym:
                ax.annotate(name, (r["conversations"], r["automation_suitability"]), fontsize=6.5,
                            xytext=(4, 3), textcoords="offset points", color=viz.TEXT)
        ax.text(0.99, 0.99, "automate first", transform=ax.transAxes, ha="right", va="top", fontsize=9,
                color=viz.SERIES[5], weight="bold")
        ax.set_xlabel("conversations (volume)")
        ax.set_ylabel("automation suitability")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title("Chatbot automation opportunities (sub-topics)")
        viz.save(fig, d / "05_automation_matrix.png")
        facts["automation_candidates"] = cand[(cand["conversations"] >= xm) & (cand["automation_suitability"] >= ym)] \
            .sort_values("conversations", ascending=False)[["conversations", "automation_suitability"]].round(3).to_dict(orient="index")

    # ---- deliverable table -------------------------------------------------------------
    cols = ["conv_id", "row_id", "main_topic", "sub_topic", "issue_summary", "request_type", "sentiment_start",
            "sentiment_end", "sentiment_overall", "sentiment_shift", "resolution", "escalated", "handoff",
            "score_resolution", "score_accuracy", "score_empathy", "score_clarity", "customer_effort",
            "quality", "outcome", "efficiency", "composite", "band", "failed", "quality_rationale",
            "n_turns", "n_customer_turns", "n_hold_signals", "words_total", "model", "prompt_version"]
    out = df[[c for c in cols if c in df]].copy()
    for c in ["quality", "outcome", "efficiency"]:
        out[c] = (out[c] * 100).round(1)
    out["composite"] = out["composite"].round(1)
    with pd.ExcelWriter(rd / "conversation_results.xlsx") as xw:
        out.to_excel(xw, sheet_name="conversations", index=False)
        for name, t in sheets.items():
            t.to_excel(xw, sheet_name=name)
        pd.DataFrame([{"column": c} for c in out.columns]).to_excel(xw, sheet_name="columns", index=False)
    (d / "facts.json").write_text(json.dumps(facts, indent=2, default=str))
    log.info("insights written; key facts: neg_start=%.0f%%, recovery=%s, failed=%.0f%%",
             100 * facts["neg_start_share"], facts["recovery_rate_of_neg_start"], 100 * facts["failed_share"])


if __name__ == "__main__":
    main()
