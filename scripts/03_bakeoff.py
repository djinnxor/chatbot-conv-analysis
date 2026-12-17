"""Model selection ("bake-off") on the DEV split only.

Every candidate gets the SAME prompt (only one variable changes at a time).
Decision rule, fixed BEFORE running (pre-registered):
  1. Must-pass: valid JSON on first pass >= 98%, full run fits the time budget (config max_full_run_hours),
     fits in memory (it ran), commercial-use licence.
  2. Rank by mean of [sentiment_overall macro-F1, issue_area macro-F1].
  3. If the top two are within 0.02, choose the faster model (median latency).
Run:  python scripts/03_bakeoff.py                       # all candidates, prompt from config
      python scripts/03_bakeoff.py --models qwen3.5:9b --prompt-versions v1 v2   # prompt ablation on winner
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir, safe_name  # noqa: E402
from src.llm import LocalLLM, run_stats, run_task  # noqa: E402
from src.metrics import bootstrap_ci, cls_report, plot_confusion  # noqa: E402
from src.tasks import (ANALYSIS_SCHEMA, SENTIMENTS, analysis_builder, classify_builder,  # noqa: E402
                       classify_schema)

LICENCES = {"qwen": "Apache-2.0 (commercial OK)", "gemma": "Gemma Terms of Use (commercial OK, use policy)",
            "llama": "Llama Community Licence", "mistral": "Apache-2.0"}


def load_split(cfg, split: str) -> pd.DataFrame:
    clean = out_dir(cfg, "clean")
    lab_path = clean / "labels.parquet"
    if not lab_path.exists():
        sys.exit("labels.parquet missing: put the original labels file in data/labels/ and re-run 01_clean_eda.py")
    conv = pd.read_parquet(clean / "conversations.parquet")
    lab = pd.read_parquet(lab_path)
    return conv.merge(lab, on="conv_id").query("split == @split").reset_index(drop=True)


def evaluate_run(cfg, df: pd.DataFrame, model: str, version: str, base: Path, workers: int) -> dict:
    llm = LocalLLM(cfg, model=model)
    items = df[["conv_id", "text_masked"]].to_dict("records")
    a_path = base / "analysis.jsonl"
    res = run_task(llm, items, analysis_builder(version), ANALYSIS_SCHEMA, a_path, workers, f"{model} {version} analysis")
    out = pd.DataFrame([{"conv_id": r["conv_id"], **r["output"]} for r in res])
    m = df.merge(out, on="conv_id", how="inner")

    # topic benchmark: classify the model's own issue summary into the 6 original areas (names only)
    areas = sorted(df["issue_area"].unique())
    block = "\n".join(f"- {a}" for a in areas)
    c_path = base / "classify_area.jsonl"
    cres = run_task(llm, m[["conv_id", "issue_summary", "request_type"]].to_dict("records"), classify_builder(block),
                    classify_schema(areas), c_path, workers, f"{model} {version} area")
    m = m.merge(pd.DataFrame([{"conv_id": r["conv_id"], "pred_area": r["output"]["label"]} for r in cres]), on="conv_id")

    s_overall = cls_report(m["customer_sentiment"], m["sentiment_overall"], SENTIMENTS)
    s_start = cls_report(m["customer_sentiment"], m["sentiment_start"], SENTIMENTS)
    area = cls_report(m["issue_area"], m["pred_area"], areas)
    st = run_stats(a_path)
    plot_confusion(m["customer_sentiment"], m["sentiment_overall"], SENTIMENTS,
                   f"Sentiment - {model} ({version}), dev", base / "cm_sentiment.png")
    plot_confusion(m["issue_area"], m["pred_area"], areas, f"Issue area - {model} ({version}), dev", base / "cm_area.png")
    m.to_parquet(base / "dev_predictions.parquet", index=False)
    family = next((v for k, v in LICENCES.items() if k in model), "check licence")
    return {
        "model": model, "prompt": version, "n": len(m),
        "sent_overall_f1": s_overall["macro_f1"],
        "sent_overall_f1_ci": bootstrap_ci(m["customer_sentiment"], m["sentiment_overall"], SENTIMENTS),
        "sent_overall_kappa": s_overall["cohen_kappa"], "sent_start_f1": s_start["macro_f1"],
        "area_f1": area["macro_f1"], "area_f1_ci": bootstrap_ci(m["issue_area"], m["pred_area"], areas),
        "area_acc": area["accuracy"], "area_kappa": area["cohen_kappa"],
        "valid_json_first_pass": st.get("valid_json_first_pass"), "latency_median_s": st.get("latency_median_s"),
        "latency_p90_s": st.get("latency_p90_s"),
        "wall_s_per_conv": st.get("wall_s_per_item"),
        "est_full_run_h": round((st.get("wall_s_per_item") or 0) * 997 / 3600, 2),
        "licence": family,
        "per_class_sentiment_f1": s_overall["per_class_f1"],
    }


def decide(df: pd.DataFrame, max_hours: float) -> dict:
    ok = df[(df["valid_json_first_pass"] >= 0.98) & (df["est_full_run_h"] <= max_hours)].copy()
    if ok.empty:
        return {"winner": None, "reason": f"no model passed the gates (JSON >= 98%, full run <= {max_hours} h)"}
    ok["main_score"] = (ok["sent_overall_f1"] + ok["area_f1"]) / 2
    ok = ok.sort_values("main_score", ascending=False)
    top = ok.iloc[0]
    reason = f"highest mean macro-F1 ({top.main_score:.3f})"
    if len(ok) > 1 and top.main_score - ok.iloc[1].main_score <= 0.02:
        two = ok.iloc[:2].sort_values("wall_s_per_conv")
        if two.iloc[0]["model"] != top["model"]:
            reason = (f"within 0.02 of {top['model']} ({two.iloc[0].main_score:.3f} vs {top.main_score:.3f}) "
                      f"and faster ({two.iloc[0].wall_s_per_conv}s vs {top.wall_s_per_conv}s per conversation)")
        top = two.iloc[0]
    return {"winner": top["model"], "prompt": top["prompt"], "reason": reason}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=cfg["llm"]["candidates"])
    ap.add_argument("--prompt-versions", nargs="+", default=[cfg["prompt_version"]])
    ap.add_argument("--n", type=int, default=None, help="limit dev items (smoke test)")
    args = ap.parse_args()

    dev = load_split(cfg, "dev")
    if args.n:
        dev = dev.head(args.n)
    log.info("dev set: %d conversations", len(dev))
    rows = []
    for model in args.models:
        for v in args.prompt_versions:
            base = out_dir(cfg, "bakeoff", safe_name(model), v)
            rows.append(evaluate_run(cfg, dev, model, v, base, cfg["llm"]["workers"]))
            log.info("%s %s -> sentiment F1 %.3f | area F1 %.3f | %.1fs/conv", model, v,
                     rows[-1]["sent_overall_f1"], rows[-1]["area_f1"], rows[-1]["wall_s_per_conv"] or -1)
    res = pd.DataFrame(rows)
    d = out_dir(cfg, "bakeoff")
    # merge with earlier runs so the table accumulates (e.g. ablation run later)
    old = d / "results.csv"
    if old.exists():
        prev = pd.read_csv(old)
        prev = prev[~prev.set_index(["model", "prompt"]).index.isin(res.set_index(["model", "prompt"]).index)]
        res = pd.concat([prev, res], ignore_index=True)
    res.to_csv(old, index=False)
    decision = decide(res, cfg["llm"].get("max_full_run_hours", 99))
    (d / "decision.json").write_text(json.dumps(decision, indent=2))
    print(res.drop(columns=["per_class_sentiment_f1"], errors="ignore").to_string(index=False))
    log.info("DECISION: %s", decision)
    log.info("-> set llm.model (and prompt_version) in config.yaml accordingly")


if __name__ == "__main__":
    main()
