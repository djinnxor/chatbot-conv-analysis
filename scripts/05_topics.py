"""Stage 5: Main Topic & Sub-topic definition = Topic Discovery -> Taxonomy -> Classification.

Step A (default): DISCOVERY, no predefined labels.
  1. Embed each LLM issue summary with a local multilingual embedding model (bge-m3).
     Why summaries, not raw transcripts: every transcript opens with the same greeting script
     ("Thank you for calling BrownBox..."), which would dominate the embedding and cluster by template.
  2. UMAP -> 5-d (density-based clustering works poorly in 1024-d: distances concentrate).
  3. HDBSCAN: finds clusters of varying density, no need to fix k, marks outliers as noise.
  4. LLM names each cluster from its most central examples (= SUB-topics) + c-TF-IDF keywords for transparency.
  5. LLM groups sub-topics into 5-8 MAIN topics.
  -> outputs/topics/taxonomy_draft.yaml : REVIEW, edit names/merge if needed, save as taxonomy.yaml
Step B (--classify): CLASSIFICATION into the fixed (reviewed) taxonomy. Default 'embed': a conversation
  keeps its cluster's sub-topic; HDBSCAN outliers go to the nearest sub-topic centroid (no extra LLM calls).
  Option 'llm' (config topics.classify_method): enum-constrained LLM classification of each summary.
  Main topic is derived from the sub-topic, so the hierarchy is always consistent.
Run:  python scripts/05_topics.py            then review   then   python scripts/05_topics.py --classify
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, log, out_dir  # noqa: E402
from src.llm import LocalLLM, run_task  # noqa: E402
from src.tasks import (GROUP_SYSTEM, NAME_SCHEMA, NAME_SYSTEM, classify_builder,  # noqa: E402
                       classify_schema, group_schema)
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

STOP = set("""the a an to of for and or in on with by from is was be my not no after before about due their his her
customer wants asks wanting asking request requests issue issues problem received receive order ordered item product
how can could cannot unable""".split())


def keywords(texts: list[str], all_counts: Counter, n_docs: int, k: int = 6) -> list[str]:
    """class-based TF-IDF (BERTopic style): words frequent in this cluster but rare overall."""
    c = Counter(w for t in texts for w in set(re.findall(r"[a-z]+", t.lower())) if w not in STOP and len(w) > 2)
    score = {w: (n / len(texts)) * np.log(1 + n_docs / all_counts[w]) for w, n in c.items()}
    return [w for w, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]


def discover(cfg: dict) -> None:
    import umap
    from sklearn.cluster import HDBSCAN

    d = out_dir(cfg, "topics")
    an = pd.read_parquet(out_dir(cfg, "analysis") / "analysis.parquet")
    texts = an["issue_summary"].fillna("").tolist()
    llm = LocalLLM(cfg)
    emb_path = d / "embeddings.npy"
    if emb_path.exists() and np.load(emb_path).shape[0] == len(texts):
        X = np.load(emb_path)
    else:
        X = np.asarray(llm.embed(texts, cfg["embedding"]["model"]), dtype=np.float32)
        np.save(emb_path, X)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)

    t = cfg["topics"]
    U = umap.UMAP(n_neighbors=t["umap_neighbors"], n_components=t["umap_components"], metric="cosine",
                  min_dist=0.0, random_state=cfg["seed"]).fit_transform(X)
    U2 = umap.UMAP(n_neighbors=t["umap_neighbors"], n_components=2, metric="cosine", min_dist=0.1,
                   random_state=cfg["seed"]).fit_transform(X)
    lab = HDBSCAN(min_cluster_size=t["min_cluster_size"], min_samples=t["min_samples"]).fit_predict(U)
    an["cluster"] = lab
    an["x"], an["y"] = U2[:, 0], U2[:, 1]
    noise = float((lab == -1).mean())
    log.info("HDBSCAN: %d clusters, noise %.1f%%", lab.max() + 1, 100 * noise)

    all_counts = Counter(w for s in texts for w in set(re.findall(r"[a-z]+", s.lower())))
    clusters = []
    items = []
    for cid in sorted(set(lab) - {-1}):
        idx = np.where(lab == cid)[0]
        centroid = X[idx].mean(0)
        central = idx[np.argsort(-(X[idx] @ centroid))][:12]
        ex = [texts[i] for i in central]
        clusters.append({"id": int(cid), "size": int(len(idx)), "keywords": keywords([texts[i] for i in idx], all_counts, len(texts)),
                         "examples": ex[:6]})
        items.append({"conv_id": f"cluster{cid}", "examples": ex})

    named = run_task(llm, items, lambda it: (NAME_SYSTEM, "Issue summaries:\n" + "\n".join(f"- {e}" for e in it["examples"])),
                     NAME_SCHEMA, d / "cluster_names.jsonl", 1, "name clusters")
    names = {r["conv_id"]: r["output"] for r in named}
    seen = Counter()
    for c in clusters:
        n = names.get(f"cluster{c['id']}", {"name": f"Cluster {c['id']}", "description": ""})
        seen[n["name"]] += 1                       # two clusters can get the same name: keep labels unique
        c["name"] = n["name"] if seen[n["name"]] == 1 else f"{n['name']} ({seen[n['name']]})"
        c["description"] = n["description"]

    listing = "\n".join(f"{i}. {c['name']}: {c['description']} ({c['size']} conversations)" for i, c in enumerate(clusters))
    g = llm.chat_json(GROUP_SYSTEM, listing, group_schema(len(clusters)))
    assigned, mains = set(), []
    if g["ok"]:
        for m in g["output"]["main_topics"]:
            ids = [i for i in m["sub_topic_ids"] if 0 <= i < len(clusters) and i not in assigned]
            assigned.update(ids)
            if ids:
                mains.append({"name": m["name"], "description": m["description"], "subs": ids})
    left = [i for i in range(len(clusters)) if i not in assigned]
    if left:
        mains.append({"name": "Other / Unassigned", "description": "review manually", "subs": left})

    taxonomy = {"main_topics": [{
        "name": m["name"], "description": m["description"],
        "sub_topics": [{"name": clusters[i]["name"], "description": clusters[i]["description"],
                        "cluster_ids": [clusters[i]["id"]],
                        "size": clusters[i]["size"], "keywords": clusters[i]["keywords"],
                        "examples": clusters[i]["examples"][:3]} for i in m["subs"]]} for m in mains],
        "_discovery": {"n_clusters": len(clusters), "noise_share": round(noise, 3)}}
    (d / "taxonomy_draft.yaml").write_text(yaml.safe_dump(taxonomy, sort_keys=False, allow_unicode=True, width=120))
    an[["conv_id", "cluster", "x", "y"]].to_parquet(d / "discovery.parquet", index=False)
    log.info("REVIEW outputs/topics/taxonomy_draft.yaml -> edit -> save as outputs/topics/taxonomy.yaml -> run --classify")


def classify(cfg: dict) -> None:
    d = out_dir(cfg, "topics")
    tx_path = d / "taxonomy.yaml"
    if not tx_path.exists():
        sys.exit("outputs/topics/taxonomy.yaml not found: review taxonomy_draft.yaml and save it as taxonomy.yaml")
    tx = yaml.safe_load(tx_path.read_text())
    sub2main, lines = {}, []
    for m in tx["main_topics"]:
        for s in m["sub_topics"]:
            sub2main[s["name"]] = m["name"]
            lines.append(f"- {s['name']}: {s.get('description', '')}")
    an = pd.read_parquet(out_dir(cfg, "analysis") / "analysis.parquet")
    method = cfg["topics"].get("classify_method", "embed")
    if method == "embed":
        out = classify_embed(cfg, tx, an, d)
    else:
        labels = list(sub2main) + ["Other"]
        lines.append("- Other: none of the above")
        llm = LocalLLM(cfg)
        res = run_task(llm, an[["conv_id", "issue_summary", "request_type"]].to_dict("records"),
                       classify_builder("\n".join(lines)), classify_schema(labels), d / "classify_taxonomy.jsonl",
                       cfg["llm"]["workers"], "classify taxonomy")
        out = pd.DataFrame([{"conv_id": r["conv_id"], "sub_topic": r["output"]["label"], "assigned_by": "llm"} for r in res])
    out["main_topic"] = out["sub_topic"].map(sub2main).fillna("Other")
    disc = d / "discovery.parquet"
    if disc.exists():
        out = out.merge(pd.read_parquet(disc), on="conv_id", how="left", suffixes=("", "_d"))
    out.to_parquet(d / "topics.parquet", index=False)
    plots(out, d)
    log.info("topics: %s", out["main_topic"].value_counts().to_dict())


def classify_embed(cfg: dict, tx: dict, an: pd.DataFrame, d: Path) -> pd.DataFrame:
    """Sub-topic = the (reviewed) cluster a conversation belongs to; HDBSCAN noise points go to the
    nearest sub-topic centroid (cosine). No extra LLM calls; merges/renames made in taxonomy.yaml are
    respected through 'cluster_ids'."""
    disc = pd.read_parquet(d / "discovery.parquet")
    X = np.load(d / "embeddings.npy")
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    assert len(X) == len(disc) == len(an), "re-run discovery: embeddings and analysis are out of sync"
    cid2sub = {cid: s["name"] for m in tx["main_topics"] for s in m["sub_topics"] for cid in s.get("cluster_ids", [])}
    subs = sorted(set(cid2sub.values()))
    cl = disc["cluster"].values
    cent = np.stack([X[np.isin(cl, [c for c, n in cid2sub.items() if n == s])].mean(0) for s in subs])
    cent = cent / np.linalg.norm(cent, axis=1, keepdims=True)
    sims = X @ cent.T
    rows = []
    for i, c in enumerate(cl):
        if c in cid2sub:
            rows.append((disc["conv_id"].iat[i], cid2sub[c], "cluster", float(sims[i, subs.index(cid2sub[c])])))
        else:
            j = int(sims[i].argmax())
            rows.append((disc["conv_id"].iat[i], subs[j], "nearest_centroid", float(sims[i, j])))
    out = pd.DataFrame(rows, columns=["conv_id", "sub_topic", "assigned_by", "similarity"])
    log.info("assigned by cluster: %d, by nearest centroid: %d", (out.assigned_by == "cluster").sum(),
             (out.assigned_by == "nearest_centroid").sum())
    return out


def plots(t: pd.DataFrame, d: Path) -> None:
    mc = t["main_topic"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(mc) + 1))
    viz.barh(ax, mc.index.tolist(), mc.values.tolist(), fmt="{:.0f}")
    for i, v in enumerate(mc.values):
        ax.text(v * 0.5, i, f"{v / mc.sum():.0%}", va="center", ha="center", fontsize=8, color="white")
    ax.set_title("Main topics (conversations)")
    viz.save(fig, d / "main_topics.png")

    sc = t.groupby(["main_topic", "sub_topic"]).size().reset_index(name="n").sort_values(["main_topic", "n"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(sc) + 1))
    mains = mc.index.tolist()
    colors = [viz.SERIES[mains.index(m) % 8] for m in sc["main_topic"]]
    ax.barh(range(len(sc)), sc["n"], color=colors, height=0.7)
    ax.set_yticks(range(len(sc)), [f"{s}" for s in sc["sub_topic"]], fontsize=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=viz.SERIES[i % 8]) for i in range(len(mains))]
    ax.legend(handles, mains, fontsize=7, loc="lower right")
    ax.set_title("Sub-topics, coloured by main topic")
    viz.save(fig, d / "sub_topics.png")

    if "x" in t and t["x"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(t["x"], t["y"], s=6, c="#9c9c9c", alpha=0.6, linewidths=0)
        for s, g in t.groupby("sub_topic"):
            if len(g) >= 15:
                ax.text(g["x"].median(), g["y"].median(), s, fontsize=6.5, ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", lw=0.5))
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        ax.set_title("Topic map: issue summaries (UMAP of bge-m3 embeddings)")
        viz.save(fig, d / "topic_map.png")


if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--classify", action="store_true")
    ap.add_argument("--accept-draft", action="store_true", help="use taxonomy_draft.yaml as-is (skip manual review)")
    a = ap.parse_args()
    if a.accept_draft:
        d = out_dir(cfg, "topics")
        (d / "taxonomy.yaml").write_text((d / "taxonomy_draft.yaml").read_text())
    classify(cfg) if (a.classify or a.accept_draft) else discover(cfg)
