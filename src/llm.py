"""Stage 2: thin client for a LOCAL Ollama server.

Design choices (and why):
  * Structured output: the JSON Schema is passed in `format`, so decoding is constrained to
    valid JSON with allowed enum values -> no free-text labels to clean up afterwards.
    We still validate every response (belt and braces) and retry on failure.
  * temperature 0 + fixed seed: same input -> same output, so runs are reproducible.
  * think=false: classification does not need long hidden reasoning; it would only add latency.
  * Locality guard: refuses any host that is not localhost unless explicitly allowed,
    so the "data never leaves the machine" requirement is enforced in code, not just promised.
  * Resumable runs: every result is appended to a JSONL file immediately; a crash or a
    closed laptop loses nothing and the next run continues where it stopped.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import jsonschema
import requests
from tqdm import tqdm

from .common import append_jsonl, log, read_jsonl

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class LocalLLM:
    def __init__(self, cfg: dict, model: str | None = None, allow_remote: bool = False):
        c = cfg["llm"]
        self.host = c["host"].rstrip("/")
        if urlparse(self.host).hostname not in LOCAL_HOSTS and not allow_remote:
            raise RuntimeError(f"Refusing non-local LLM host {self.host}: data must stay on this machine.")
        self.model = model or c["model"]
        self.options = {"temperature": c["temperature"], "seed": c["seed"], "num_ctx": c["num_ctx"]}
        self.max_retries = c["max_retries"]
        self.timeout = c["timeout_s"]
        self.think = c.get("think", False)
        self._think_supported = True

    # ---- core call -------------------------------------------------------------------
    def chat_json(self, system: str, user: str, schema: dict) -> dict:
        """Return {'output': dict|None, 'ok': bool, 'error': str|None, 'latency_s', 'prompt_tokens', 'eval_tokens', 'attempts'}"""
        payload = {
            "model": self.model, "stream": False, "format": schema, "options": self.options,
            "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        last_err, t0 = None, time.time()
        for attempt in range(1, self.max_retries + 1):
            if self._think_supported:
                payload["think"] = self.think
            else:
                payload.pop("think", None)
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                if r.status_code == 400 and "think" in r.text.lower() and self._think_supported:
                    self._think_supported = False          # model has no thinking switch
                    continue
                r.raise_for_status()
                data = r.json()
                content = data["message"]["content"]
                out = json.loads(content)
                jsonschema.validate(out, schema)
                return {"output": out, "ok": True, "error": None, "attempts": attempt,
                        "latency_s": round(time.time() - t0, 2),
                        "prompt_tokens": data.get("prompt_eval_count"), "eval_tokens": data.get("eval_count")}
            except (requests.RequestException, json.JSONDecodeError, jsonschema.ValidationError, KeyError) as e:
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(1.0 * attempt)
        return {"output": None, "ok": False, "error": last_err, "attempts": self.max_retries,
                "latency_s": round(time.time() - t0, 2), "prompt_tokens": None, "eval_tokens": None}

    # ---- embeddings ------------------------------------------------------------------
    def embed(self, texts: list[str], model: str, batch: int = 32) -> list[list[float]]:
        vecs = []
        for i in tqdm(range(0, len(texts), batch), desc=f"embed {model}"):
            r = requests.post(f"{self.host}/api/embed", json={"model": model, "input": texts[i:i + batch]},
                              timeout=self.timeout)
            r.raise_for_status()
            vecs += r.json()["embeddings"]
        return vecs


def run_task(llm: LocalLLM, items: list[dict], build: Callable[[dict], tuple[str, str]], schema: dict,
             out_path: Path, workers: int = 1, desc: str = "") -> list[dict]:
    """Run one structured-output task over items (each has 'conv_id'). Resumable via out_path (JSONL)."""
    done = {r["conv_id"]: r for r in read_jsonl(out_path) if r.get("ok")}
    todo = [it for it in items if it["conv_id"] not in done]
    if todo:
        log.info("%s: %d done, %d to run with %s", desc or out_path.name, len(done), len(todo), llm.model)

    def one(it):
        system, user = build(it)
        res = llm.chat_json(system, user, schema)
        res.update({"conv_id": it["conv_id"], "model": llm.model, "ts": round(time.time(), 2)})
        return res

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(one, it) for it in todo]
        for f in tqdm(as_completed(futs), total=len(futs), desc=desc or "llm"):
            res = f.result()
            append_jsonl(out_path, res)
            if res["ok"]:
                done[res["conv_id"]] = res
    failed = len(items) - len(done)
    if failed:
        log.warning("%s: %d items still failing (re-run the script to retry them)", desc, failed)
    return [done[it["conv_id"]] for it in items if it["conv_id"] in done]


def run_stats(out_path: Path) -> dict:
    """Reliability and speed stats over ALL attempts logged (including failures)."""
    rows = read_jsonl(out_path)
    if not rows:
        return {}
    first = {}
    for r in rows:                      # first logged result per item = what a single pass produced
        first.setdefault(r["conv_id"], r)
    ok_first = [r for r in first.values() if r["ok"]]
    lat = sorted(r["latency_s"] for r in ok_first)
    ts = sorted(r["ts"] for r in first.values() if r.get("ts"))
    # wall-clock seconds per item (captures parallelism); falls back to median latency
    wall = (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 2 else (lat[len(lat) // 2] if lat else None)
    return {
        "items": len(first),
        "valid_json_first_pass": round(len(ok_first) / len(first), 4),
        "needed_retry": sum(1 for r in ok_first if r.get("attempts", 1) > 1),
        "latency_median_s": lat[len(lat) // 2] if lat else None,
        "latency_p90_s": lat[int(len(lat) * 0.9)] if lat else None,
        "latency_total_min": round(sum(lat) / 60, 1),
        "wall_s_per_item": round(wall, 2) if wall else None,
    }
