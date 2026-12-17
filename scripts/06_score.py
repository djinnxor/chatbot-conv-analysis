"""Stage 6: Conversation Quality & Performance Scoring.

Composite (0-100) = 100 * (w_q*Quality + w_o*Outcome + w_e*Efficiency)        (weights in config.yaml)

  Quality    (LLM-as-judge rubric)  mean of resolution, accuracy, empathy, clarity (1-5) -> rescaled 0-1
  Outcome    (what the customer got) 0.6 * resolution status + 0.4 * customer's END sentiment
  Efficiency (rule-based, no LLM)    1 - mean percentile of [customer turns, hold/wait signals] - handoff penalty

Why mixed sources: the LLM judges what rules cannot (empathy, accuracy); rules measure what the LLM
estimates poorly (counts). Mixing also limits the impact of any single LLM-judge bias.
Robustness: rankings are recomputed under alternative weightings (sensitivity analysis), and LLM vs
rule-based signals are cross-checked (escalation agreement, effort correlation).
Run:  python scripts/06_score.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir  # noqa: E402
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RES = {"resolved": 1.0, "pending_follow_up": 0.6, "unresolved": 0.0}
SENT = {"frustrated": 0.0, "negative": 0.25, "neutral": 0.6, "positive": 1.0}
SENT_NUM = {"frustrated": -2, "negative": -1, "neutral": 0, "positive": 1}
BANDS = [(80, "Excellent"), (65, "Good"), (50, "Needs attention"), (-1, "Poor")]
ALT_WEIGHTS = {"equal": (1 / 3, 1 / 3, 1 / 3), "quality_heavy": (0.7, 0.2, 0.1),
               "outcome_heavy": (0.3, 0.5, 0.2), "efficiency_heavy": (0.4, 0.2, 0.4)}


def build(cfg: dict) -> pd.DataFrame:
    conv = pd.read_parquet(out_dir(cfg, "clean") / "conversations.parquet")
    an = pd.read_parquet(out_dir(cfg, "analysis") / "analysis.parquet")
    df = conv.drop(columns=["conversation", "text_masked"]).merge(an, on="conv_id")
    tp = out_dir(cfg, "topics") / "topics.parquet"
    if tp.exists():
        df = df.merge(pd.read_parquet(tp)[["conv_id", "main_topic", "sub_topic"]], on="conv_id", how="left")

    rub = ["score_resolution", "score_accuracy", "score_empathy", "score_clarity"]
    df["quality"] = (df[rub].mean(axis=1) - 1) / 4
    df["outcome"] = 0.6 * df["resolution"].map(RES) + 0.4 * df["sentiment_end"].map(SENT)
    pr = lambda s: s.rank(pct=True, method="average")  # noqa: E731
    df["efficiency"] = (1 - (pr(df["n_customer_turns"]) + pr(df["n_hold_signals"])) / 2 - 0.25 * df["handoff"]).clip(0, 1)
    w = cfg["scoring"]["weights"]
    df["composite"] = 100 * (w["quality"] * df["quality"] + w["outcome"] * df["outcome"] + w["efficiency"] * df["efficiency"])
    df["band"] = df["composite"].map(lambda v: next(b for t, b in BANDS if v >= t))
    df["sentiment_shift"] = df["sentiment_end"].map(SENT_NUM) - df["sentiment_start"].map(SENT_NUM)
    df["recovered"] = (df["sentiment_start"].isin(["frustrated", "negative"]) & df["sentiment_end"].isin(["neutral", "positive"])).astype(int)
    df["failed"] = ((df["resolution"] == "unresolved") | (df["composite"] < 50) |
                    df["sentiment_end"].isin(["frustrated", "negative"])).astype(int)
    return df


def robustness(df: pd.DataFrame) -> dict:
    base = df["composite"]
    out = {}
    for name, (q, o, e) in ALT_WEIGHTS.items():
        alt = 100 * (q * df["quality"] + o * df["outcome"] + e * df["efficiency"])
        top_b, top_a = set(base.nlargest(100).index), set(alt.nlargest(100).index)
        bot_b, bot_a = set(base.nsmallest(100).index), set(alt.nsmallest(100).index)
        out[name] = {"spearman_vs_base": round(float(spearmanr(base, alt).statistic), 3),
                     "top100_overlap": len(top_b & top_a) / 100, "bottom100_overlap": len(bot_b & bot_a) / 100}
    checks = {
        "escalation_llm_vs_rule_kappa": round(cohen_kappa_score(df["escalated"].astype(int), df["handoff"]), 3),
        "escalation_llm_rate": round(df["escalated"].mean(), 3), "handoff_rule_rate": round(df["handoff"].mean(), 3),
        "effort_llm_vs_turns_spearman": round(spearmanr(df["customer_effort"], df["n_customer_turns"]).statistic, 3),
        "effort_llm_vs_holds_spearman": round(spearmanr(df["customer_effort"], df["n_hold_signals"]).statistic, 3),
        "quality_vs_outcome_spearman": round(spearmanr(df["quality"], df["outcome"]).statistic, 3),
        "rubric_score_distribution": {c: df[c].value_counts().sort_index().to_dict() for c in
                                      ["score_resolution", "score_accuracy", "score_empathy", "score_clarity"]},
    }
    return {"weight_sensitivity": out, "cross_checks": checks}


def plots(df: pd.DataFrame, d: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(df["composite"], bins=30, color=viz.SERIES[0], edgecolor="white", linewidth=0.6)
    for t, b in BANDS[:-1]:
        ax.axvline(t, color=viz.TEXT2, lw=0.8, ls=":")
        ax.text(t + 0.5, ax.get_ylim()[1] * 0.9, b, fontsize=7, color=viz.TEXT2)
    ax.set_title("Composite conversation score")
    ax.set_xlabel("score (0-100)")
    ax.set_ylabel("conversations")
    viz.save(fig, d / "score_distribution.png")

    order = viz.SENTIMENT_ORDER
    tm = pd.crosstab(df["sentiment_start"], df["sentiment_end"]).reindex(index=order, columns=order, fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    pct = tm.div(tm.sum(1).clip(lower=1), axis=0)
    ax.imshow(pct, cmap=viz.SEQ, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(4), order), ax.set_yticks(range(4), order)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{pct.iloc[i, j]:.0%}\n({tm.iloc[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if pct.iloc[i, j] > 0.55 else viz.TEXT)
    ax.set_xlabel("customer sentiment at END"), ax.set_ylabel("customer sentiment at START")
    ax.set_title("Sentiment journey (start -> end)")
    viz.save(fig, d / "sentiment_transition.png")

    if "main_topic" in df:
        comp = df.groupby("main_topic")[["quality", "outcome", "efficiency", "composite"]].mean()
        comp[["quality", "outcome", "efficiency"]] *= 100
        comp = comp.sort_values("composite")
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(comp) + 1.2))
        ax.imshow(comp.values, cmap=viz.SEQ, aspect="auto", vmin=0, vmax=100)
        ax.grid(False)
        ax.set_xticks(range(4), ["Quality", "Outcome", "Efficiency", "Composite"])
        ax.set_yticks(range(len(comp)), comp.index)
        for i in range(len(comp)):
            for j in range(4):
                v = comp.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else viz.TEXT)
        ax.set_title("Score components by main topic (0-100)")
        viz.save(fig, d / "score_by_topic.png")


def main() -> None:
    cfg = load_config()
    d = out_dir(cfg, "scoring")
    df = build(cfg)
    df.to_parquet(d / "scores.parquet", index=False)
    rb = robustness(df)
    rb["band_distribution"] = df["band"].value_counts().to_dict()
    rb["composite_summary"] = df["composite"].describe().round(2).to_dict()
    (d / "robustness.json").write_text(json.dumps(rb, indent=2, default=str))
    plots(df, d)
    log.info("scores: mean %.1f | bands %s", df["composite"].mean(), rb["band_distribution"])
    log.info("sensitivity: %s", {k: float(v["spearman_vs_base"]) for k, v in rb["weight_sensitivity"].items()})


if __name__ == "__main__":
    main()
