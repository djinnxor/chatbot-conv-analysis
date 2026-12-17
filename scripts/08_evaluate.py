"""Evaluation of the deployed pipeline on the held-out TEST split (never used for model/prompt choices).

1. Sentiment: local LLM vs original customer_sentiment (macro-F1, kappa, 95% bootstrap CI, confusion).
2. Topic benchmark: LLM classifies its issue summary into the original 6 issue areas (names only).
3. Taxonomy alignment: discovered main/sub topics vs original area/category (NMI, ARI) - our taxonomy was
   built WITHOUT labels, so high NMI = the discovery found the real structure.
4. Construct validity of the score: composite should rise with agent experience and fall with complexity.
5. Blind manual audit: 50 test conversations; for each, two sentiment answers (model / original label) shown
   as A/B in random order. Fill the 'verdict' column, then run with --score-audit.
Run:  python scripts/08_evaluate.py            (add --skip-area to avoid the ~30 min of extra LLM calls)
      python scripts/08_evaluate.py --score-audit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir  # noqa: E402
from src.llm import LocalLLM, run_task  # noqa: E402
from src.metrics import bootstrap_ci, cls_report, plot_confusion  # noqa: E402
from src.tasks import SENTIMENTS, classify_builder, classify_schema  # noqa: E402
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def ordinal(values: pd.Series, kind: str) -> pd.Series:
    def f(v):
        s = str(v).lower()
        if kind == "experience":   # dataset values: inexperienced < junior < experienced
            if "inexperienced" in s or "new" in s:
                return 0
            return 1 if "junior" in s else 2 if ("experienced" in s or "senior" in s or "expert" in s) else 1
        return 0 if ("low" in s or "less" in s) else 2 if "high" in s else 1   # dataset uses less/medium/high
    return values.map(f)


def main(skip_area: bool) -> None:
    cfg = load_config()
    d = out_dir(cfg, "evaluation")
    lab = pd.read_parquet(out_dir(cfg, "clean") / "labels.parquet")
    sc = pd.read_parquet(out_dir(cfg, "scoring") / "scores.parquet")
    df = sc.merge(lab, on="conv_id")
    test = df[df["split"] == "test"].copy()
    R = {"n_test": len(test), "model": cfg["llm"]["model"], "prompt_version": cfg["prompt_version"]}

    # 1. sentiment
    for col in ["sentiment_overall", "sentiment_start", "sentiment_end"]:
        r = cls_report(test["customer_sentiment"], test[col], SENTIMENTS)
        r["macro_f1_ci95"] = bootstrap_ci(test["customer_sentiment"], test[col], SENTIMENTS)
        R[f"sentiment_{col}"] = r
    R["label_distribution"] = test["customer_sentiment"].value_counts(normalize=True).round(3).to_dict()
    R["majority_baseline_macro_f1"] = cls_report(test["customer_sentiment"],
                                                 [test["customer_sentiment"].mode()[0]] * len(test), SENTIMENTS)["macro_f1"]
    plot_confusion(test["customer_sentiment"], test["sentiment_overall"], SENTIMENTS,
                   "Sentiment on held-out test set", d / "cm_sentiment_test.png")

    # 2. topic benchmark on original 6 areas
    if not skip_area:
        areas = sorted(lab["issue_area"].unique())
        llm = LocalLLM(cfg)
        res = run_task(llm, test[["conv_id", "issue_summary", "request_type"]].to_dict("records"),
                       classify_builder("\n".join(f"- {a}" for a in areas)), classify_schema(areas),
                       d / "classify_area_test.jsonl", cfg["llm"]["workers"], "test area")
        pa = pd.DataFrame([{"conv_id": r["conv_id"], "pred_area": r["output"]["label"]} for r in res])
        test = test.merge(pa, on="conv_id", how="left")
        R["issue_area"] = cls_report(test["issue_area"], test["pred_area"], areas)
        R["issue_area"]["macro_f1_ci95"] = bootstrap_ci(test["issue_area"], test["pred_area"], areas)
        plot_confusion(test["issue_area"], test["pred_area"], areas, "Issue area on held-out test set",
                       d / "cm_area_test.png")

    # 3. taxonomy alignment
    if "main_topic" in test and test["main_topic"].notna().any():
        R["taxonomy_alignment"] = {
            "main_vs_area_nmi": round(normalized_mutual_info_score(test["issue_area"], test["main_topic"]), 3),
            "main_vs_area_ari": round(adjusted_rand_score(test["issue_area"], test["main_topic"]), 3),
            "sub_vs_category_nmi": round(normalized_mutual_info_score(test["issue_category"], test["sub_topic"]), 3),
            "n_main": int(test["main_topic"].nunique()), "n_sub": int(test["sub_topic"].nunique()),
        }
        ct = pd.crosstab(test["main_topic"], test["issue_area"], normalize="index")
        fig, ax = plt.subplots(figsize=(1.2 * ct.shape[1] + 3, 0.5 * ct.shape[0] + 1.8))
        ax.imshow(ct.values, cmap=viz.SEQ, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(ct.shape[1]), ct.columns, rotation=30, ha="right")
        ax.set_yticks(range(ct.shape[0]), ct.index)
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                v = ct.values[i, j]
                if v >= 0.05:
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else viz.TEXT)
        ax.set_xlabel("original issue_area (not used to build the taxonomy)")
        ax.set_title("Discovered main topics vs original areas (row %)")
        viz.save(fig, d / "taxonomy_vs_original.png")

    # 4. construct validity (all labelled conversations; the score never saw these labels)
    cv = {}
    for col, kind in [("agent_experience_level", "experience"), ("issue_complexity", "complexity")]:
        o = ordinal(df[col], kind)
        groups = [g["composite"].values for _, g in df.groupby(col)]
        cv[col] = {"mean_composite": df.groupby(col)["composite"].mean().round(1).to_dict(),
                   "mean_quality": (df.groupby(col)["quality"].mean() * 100).round(1).to_dict(),
                   "spearman_composite": round(float(spearmanr(o, df["composite"]).statistic), 3),
                   "kruskal_p": float(f"{kruskal(*groups).pvalue:.2e}") if len(groups) > 1 else None}
    R["construct_validity"] = cv
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, col, kind in [(axes[0], "agent_experience_level", "experience"), (axes[1], "issue_complexity", "complexity")]:
        m = df.groupby(col)["composite"].agg(["mean", "count", "std"])
        m = m.loc[sorted(m.index, key=lambda v: ordinal(pd.Series([v]), kind).iat[0])]
        ax.bar(range(len(m)), m["mean"], yerr=1.96 * m["std"] / np.sqrt(m["count"]), color=viz.SERIES[0],
               width=0.6, capsize=4, error_kw={"elinewidth": 1, "ecolor": viz.TEXT2})
        ax.set_xticks(range(len(m)), [f"{i}\n(n={n})" for i, n in zip(m.index, m["count"])], fontsize=8)
        ax.set_ylim(max(0, m["mean"].min() - 15), min(100, m["mean"].max() + 8))
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Score by {col.replace('_', ' ')} (95% CI)")
    viz.save(fig, d / "construct_validity.png")

    # 5. blind audit sheet
    conv = pd.read_parquet(out_dir(cfg, "clean") / "conversations.parquet")[["conv_id", "text_masked"]]
    rng = np.random.default_rng(cfg["seed"])
    dis = test[test["sentiment_overall"] != test["customer_sentiment"]]
    agr = test[test["sentiment_overall"] == test["customer_sentiment"]]
    pick = pd.concat([dis.sample(min(30, len(dis)), random_state=cfg["seed"]),
                      agr.sample(min(20, len(agr)), random_state=cfg["seed"])]).sample(frac=1, random_state=cfg["seed"])
    flip = rng.random(len(pick)) < 0.5
    audit = pick[["conv_id", "sentiment_overall", "customer_sentiment"]].merge(conv, on="conv_id")
    audit["A"] = np.where(flip, audit["customer_sentiment"], audit["sentiment_overall"])
    audit["B"] = np.where(flip, audit["sentiment_overall"], audit["customer_sentiment"])
    audit["verdict (A/B/both/neither)"] = ""
    audit[["conv_id", "text_masked", "A", "B", "verdict (A/B/both/neither)"]].to_excel(d / "manual_audit.xlsx", index=False)
    audit[["conv_id", "sentiment_overall", "customer_sentiment", "A", "B"]].to_csv(d / "manual_audit_key.csv", index=False)

    (d / "evaluation.json").write_text(json.dumps(R, indent=2, default=str))
    log.info("TEST sentiment macro-F1 %.3f (kappa %.3f) | baseline %.3f", R["sentiment_sentiment_overall"]["macro_f1"],
             R["sentiment_sentiment_overall"]["cohen_kappa"], R["majority_baseline_macro_f1"])
    if "issue_area" in R:
        log.info("TEST issue-area macro-F1 %.3f", R["issue_area"]["macro_f1"])
    if "taxonomy_alignment" in R:
        log.info("taxonomy alignment %s", R["taxonomy_alignment"])
    log.info("construct validity %s", {k: v["spearman_composite"] for k, v in cv.items()})


def score_audit() -> None:
    cfg = load_config()
    d = out_dir(cfg, "evaluation")
    a = pd.read_excel(d / "manual_audit.xlsx").merge(pd.read_csv(d / "manual_audit_key.csv"), on=["conv_id", "A", "B"])
    v = a["verdict (A/B/both/neither)"].astype(str).str.strip().str.lower()
    a = a[v.isin(["a", "b", "both", "neither"])]
    v = v[a.index]
    model_is_a = a["A"] == a["sentiment_overall"]
    model_ok = (v == "both") | ((v == "a") & model_is_a) | ((v == "b") & ~model_is_a)
    label_ok = (v == "both") | ((v == "a") & ~model_is_a) | ((v == "b") & model_is_a)
    dis = a["sentiment_overall"] != a["customer_sentiment"]
    out = {"n_audited": int(len(a)), "model_correct": round(float(model_ok.mean()), 3),
           "label_correct": round(float(label_ok.mean()), 3),
           "on_disagreements_model_right": round(float(model_ok[dis].mean()), 3) if dis.any() else None,
           "on_disagreements_label_right": round(float(label_ok[dis].mean()), 3) if dis.any() else None}
    (d / "manual_audit_result.json").write_text(json.dumps(out, indent=2))
    log.info("audit: %s", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-area", action="store_true")
    ap.add_argument("--score-audit", action="store_true")
    a = ap.parse_args()
    score_audit() if a.score_audit else main(a.skip_area)
