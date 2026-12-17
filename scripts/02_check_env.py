"""Stage 2: Local LLM environment check.

Verifies: Ollama is running on THIS machine, required models are pulled, structured JSON output
works, embeddings work, and measures latency on one real conversation.
Run:  python scripts/02_check_env.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir  # noqa: E402
from src.llm import LocalLLM  # noqa: E402
from src.tasks import ANALYSIS_SCHEMA, analysis_builder  # noqa: E402


def main() -> None:
    cfg = load_config()
    host = cfg["llm"]["host"]
    info = {"machine": platform.platform(), "python": platform.python_version()}
    v = requests.get(f"{host}/api/version", timeout=10).json()
    info["ollama_version"] = v.get("version")
    pulled = {m["name"] for m in requests.get(f"{host}/api/tags", timeout=10).json()["models"]}
    need = set(cfg["llm"]["candidates"]) | {cfg["llm"]["model"], cfg["embedding"]["model"]}
    missing = [m for m in need if m not in pulled and f"{m}:latest" not in pulled]
    info["models_pulled"] = sorted(pulled)
    if missing:
        log.error("Missing models: %s  ->  run: %s", missing, " && ".join(f"ollama pull {m}" for m in missing))

    conv = pd.read_parquet(out_dir(cfg, "clean") / "conversations.parquet").iloc[0].to_dict()
    for m in cfg["llm"]["candidates"]:
        if m in missing:
            continue
        llm = LocalLLM(cfg, model=m)
        res = llm.chat_json(*analysis_builder(cfg["prompt_version"])(conv), ANALYSIS_SCHEMA)  # warm-up + test
        res = llm.chat_json(*analysis_builder(cfg["prompt_version"])(conv), ANALYSIS_SCHEMA)  # timed (model loaded)
        info[f"test_{m}"] = {k: res[k] for k in ("ok", "latency_s", "prompt_tokens", "eval_tokens", "error")}
        log.info("%s ok=%s latency=%.1fs", m, res["ok"], res["latency_s"])
        if res["ok"]:
            print(json.dumps(res["output"], indent=2))
    t = time.time()
    emb = LocalLLM(cfg).embed(["refund for broken blender"], cfg["embedding"]["model"])
    info["embedding_dim"] = len(emb[0])
    info["embedding_latency_s"] = round(time.time() - t, 2)
    (out_dir(cfg, "env") / "environment.json").write_text(json.dumps(info, indent=2))
    log.info("environment OK -> outputs/env/environment.json")


if __name__ == "__main__":
    main()
