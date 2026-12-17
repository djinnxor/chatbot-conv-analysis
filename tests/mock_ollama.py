"""A tiny fake Ollama server for testing the pipeline end-to-end without a model.

It returns schema-valid random JSON for /api/chat and deterministic random vectors for /api/embed.
Usage:  python tests/mock_ollama.py  (listens on :11434), then run any script.
Results are meaningless; this only checks plumbing (I/O, schemas, resume, metrics, charts).
"""
from __future__ import annotations

import hashlib
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


def sample(schema: dict, rng: random.Random):
    t = schema.get("type")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if t == "object":
        return {k: sample(v, rng) for k, v in schema["properties"].items()}
    if t == "array":
        items = schema["items"]
        if items.get("type") == "integer":
            return []
        return [sample(items, rng) for _ in range(schema.get("minItems", 1))]
    if t == "integer":
        return rng.randint(schema.get("minimum", 0), schema.get("maximum", 10))
    if t == "boolean":
        return rng.random() < 0.1
    if t == "string":
        return " ".join(rng.choice(["refund", "late", "delivery", "login", "warranty", "cancel", "order",
                                    "payment", "return", "account"]) for _ in range(5))[: schema.get("maxLength", 50)]
    return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/version":
            return self._send({"version": "mock"})
        if self.path == "/api/tags":
            return self._send({"models": [{"name": n} for n in ["qwen3.5:4b", "qwen3.5:9b", "gemma4:e4b", "bge-m3:latest"]]})
        self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/chat":
            seed = int(hashlib.md5(json.dumps(body["messages"]).encode()).hexdigest()[:8], 16)
            rng = random.Random(seed)
            schema = body["format"]
            if schema["properties"].get("main_topics"):          # grouping task: cover all ids
                n = int(body["messages"][1]["content"].count("\n") + 1)
                ids = list(range(n))
                groups = [ids[i::5] for i in range(5)]
                out = {"main_topics": [{"name": f"Main {i}", "description": "d", "sub_topic_ids": g}
                                       for i, g in enumerate(groups)]}
            else:
                out = sample(schema, rng)
            return self._send({"message": {"role": "assistant", "content": json.dumps(out)},
                               "prompt_eval_count": 600, "eval_count": 120})
        if self.path == "/api/embed":
            vecs = []
            for t in body["input"]:
                r = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                vecs.append(r.normal(size=64).tolist())
            return self._send({"embeddings": vecs})
        self._send({}, 404)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 11434), H).serve_forever()
