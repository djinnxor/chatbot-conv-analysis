"""Stage 4 (Sentiment) + per-conversation analysis with the SELECTED model, on ALL conversations.

One structured call per conversation returns: issue summary, request type, customer sentiment
(start / end / overall), resolution, escalation, and the quality rubric (used in Stage 6).
Labels are NOT read here: this is the "deployed model" run.
Resumable: if interrupted (laptop sleep, Ctrl-C), just run it again.
Run:  python scripts/04_analyze.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir, safe_name  # noqa: E402
from src.llm import LocalLLM, run_stats, run_task  # noqa: E402
from src.tasks import ANALYSIS_SCHEMA, analysis_builder  # noqa: E402


def main() -> None:
    cfg = load_config()
    model, version = cfg["llm"]["model"], cfg["prompt_version"]
    conv = pd.read_parquet(out_dir(cfg, "clean") / "conversations.parquet")
    d = out_dir(cfg, "analysis")
    path = d / f"analysis_{safe_name(model)}_{version}.jsonl"
    # reuse the identical dev-set calls from the bake-off (same model, prompt, seed -> same outputs)
    seed = out_dir(cfg, "bakeoff", safe_name(model), version) / "analysis.jsonl"
    if not path.exists() and seed.exists():
        shutil.copy(seed, path)
        log.info("seeded with %s", seed)

    llm = LocalLLM(cfg, model=model)
    res = run_task(llm, conv[["conv_id", "text_masked"]].to_dict("records"), analysis_builder(version),
                   ANALYSIS_SCHEMA, path, cfg["llm"]["workers"], f"analysis {model} {version}")
    out = pd.DataFrame([{"conv_id": r["conv_id"], **r["output"]} for r in res])
    out["model"], out["prompt_version"] = model, version
    out.to_parquet(d / "analysis.parquet", index=False)
    stats = run_stats(path)
    pd.Series(stats).to_json(d / "run_stats.json", indent=2)
    log.info("analysed %d / %d conversations; stats %s", len(out), len(conv), stats)


if __name__ == "__main__":
    main()
