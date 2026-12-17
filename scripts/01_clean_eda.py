"""Stage 1 (Data Cleaning + EDA) and Stage 3 (Conversation Preprocessing).

No LLM here. Output:
  outputs/clean/conversations.parquet   one row per usable conversation (masked text + metrics)
  outputs/clean/data_quality.json       what was removed and why
  outputs/eda/*.png, eda_summary.json   descriptive statistics and charts
If the original public labels are present, also writes outputs/clean/labels.parquet
(kept in a SEPARATE file so no pipeline step can read them by accident) with a
stratified dev/test split.

Run:  python scripts/01_clean_eda.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, log, out_dir, text_key, text_norm  # noqa: E402
from src.features import conversation_features  # noqa: E402
from src.parse import parse_conversation, to_prompt_text  # noqa: E402
from src.pii import mask  # noqa: E402
from src import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

STOP = set("""a an the and or but if to of in on for with at by from is are was were be been am i you he she it we they
me my your our us this that these those can could would should will shall may might do does did have has had not no yes
so just please sure okay ok thank thanks hi hello there here let know see help assist today any anything else great
what how when where which who why also get got like one would’ll i'm i'll i've it's that's you're we're don't can't
let's very much all now up out about into then than them their its as well need want able""".split())


def main() -> None:
    cfg = load_config()
    clean_dir, eda_dir = out_dir(cfg, "clean"), out_dir(cfg, "eda")

    raw = pd.read_excel(ROOT / cfg["paths"]["raw_data"])
    assert list(raw.columns) == ["conversation"], f"unexpected columns {raw.columns}"
    raw["row_id"] = np.arange(len(raw))
    dq = {"rows_raw": int(len(raw)), "removed": []}

    # --- cleaning -------------------------------------------------------------------
    raw["conversation"] = raw["conversation"].astype(str).str.replace("\r\n", "\n").str.strip()
    empty = raw["conversation"].isin(["", "nan"])
    dq["removed"] += [{"row_id": int(r), "reason": "empty"} for r in raw.loc[empty, "row_id"]]
    df = raw.loc[~empty].copy()

    parsed = [parse_conversation(t) for t in df["conversation"]]
    feats = pd.DataFrame([conversation_features(p) for p in parsed], index=df.index)
    df = pd.concat([df, feats], axis=1)
    df["_parsed"] = parsed

    # broken = transcript truncated to a fragment: fewer than 4 turns or no customer turn
    broken = (df["n_turns"] < 4) | (df["n_customer_turns"] == 0)
    for _, r in df.loc[broken].iterrows():
        dq["removed"].append({"row_id": int(r.row_id), "reason": "truncated_fragment",
                              "text": r.conversation[:80]})
    df = df.loc[~broken].copy()

    df["text_key"] = df["conversation"].map(text_key)
    dup = df["text_key"].duplicated(keep="first")
    dq["removed"] += [{"row_id": int(r), "reason": "exact_duplicate"} for r in df.loc[dup, "row_id"]]
    df = df.loc[~dup].copy()

    # --- preprocessing: masked, normalised transcript for the LLM ----------------------
    masked, pii_counts, per_conv = [], Counter(), []
    for p in df["_parsed"]:
        m, c = mask(to_prompt_text(p))
        masked.append(m)
        pii_counts.update(c)
        per_conv.append(c)
    df["text_masked"] = masked
    # sensitive financial data spoken by the CUSTOMER in the call (compliance signal, e.g. PCI-DSS)
    df["pii_card"] = [c.get("CARD", 0) for c in per_conv]
    df["pii_account"] = [c.get("ACCOUNT_NO", 0) for c in per_conv]
    df["conv_id"] = [f"C{r:04d}" for r in df["row_id"]]
    df["approx_tokens"] = (df["text_masked"].str.len() / 4).round().astype(int)

    dq["rows_clean"] = int(len(df))
    dq["pii_masked_counts"] = dict(pii_counts)
    dq["unparsed_lines_total"] = int(df["unparsed_lines"].sum())
    role_labels = Counter(t.label for p in df["_parsed"] for t in p.turns)
    dq["speaker_labels"] = dict(role_labels.most_common())
    events = Counter(e.lower() for p in df["_parsed"] for e in p.events)
    dq["top_events"] = dict(events.most_common(25))
    dq["missing_fields"] = {
        "conversation_id": "absent - created from row order (conv_id)",
        "user_id": "absent - cannot measure repeat contacts",
        "timestamp": "absent - response time cannot be computed; hold/wait signals used as proxy",
    }
    (clean_dir / "data_quality.json").write_text(json.dumps(dq, indent=2, ensure_ascii=False))

    keep = ["conv_id", "row_id", "text_key", "conversation", "text_masked", "approx_tokens", "pii_card", "pii_account"] + list(feats.columns)
    df[keep].to_parquet(clean_dir / "conversations.parquet", index=False)
    log.info("clean conversations: %d (removed %d)", len(df), len(dq["removed"]))

    eda(df, eda_dir)
    attach_labels(cfg, df, clean_dir)


def eda(df: pd.DataFrame, d: Path) -> None:
    s = {}
    for col in ["n_turns", "n_customer_turns", "words_total", "words_customer", "words_staff",
                "staff_talk_ratio", "n_hold_signals", "approx_tokens"]:
        q = df[col].describe(percentiles=[.25, .5, .75, .95])
        s[col] = {k: round(float(v), 2) for k, v in q.items()}
    s["first_speaker"] = df["first_speaker"].value_counts(normalize=True).round(3).to_dict()
    s["handoff_rate"] = round(float(df["handoff"].mean()), 3)
    s["followup_promised_rate"] = round(float(df["followup_promised"].mean()), 3)
    s["max_tokens"] = int(df["approx_tokens"].max())
    (d / "eda_summary.json").write_text(json.dumps(s, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, col, title, c in [(axes[0], "n_turns", "Turns per conversation", viz.SERIES[0]),
                              (axes[1], "words_total", "Words per conversation", viz.SERIES[0]),
                              (axes[2], "staff_talk_ratio", "Share of words spoken by staff", viz.SERIES[2])]:
        ax.hist(df[col], bins=30, color=c, edgecolor="white", linewidth=0.6)
        med = df[col].median()
        ax.axvline(med, color=viz.TEXT, lw=1, ls="--")
        ax.text(med, ax.get_ylim()[1] * 0.92, f" median {med:g}", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("conversations")
    viz.save(fig, d / "01_length_distributions.png")

    # who opens / handoffs / holds
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    fs = df["first_speaker"].value_counts()
    viz.barh(axes[0], [x.capitalize() for x in fs.index], fs.values.tolist())
    axes[0].set_title("Who opens the conversation")
    hs = df["n_hold_signals"].clip(upper=5).value_counts().sort_index()
    axes[1].bar([str(i) if i < 5 else "5+" for i in hs.index], hs.values, color=viz.SERIES[3], width=0.65)
    axes[1].set_title("Hold / wait signals per conversation")
    axes[1].grid(axis="x", visible=False)
    st = df["n_staff_roles"].value_counts().sort_index()
    axes[2].bar([str(i) for i in st.index], st.values, color=viz.SERIES[6], width=0.65)
    axes[2].set_title("Distinct staff members (2+ = handoff)")
    axes[2].grid(axis="x", visible=False)
    viz.save(fig, d / "02_structure.png")

    # vocabulary of customer turns (first customer turn = the stated problem)
    cnt = Counter()
    for p in df["_parsed"]:
        first = next((t.text for t in p.turns if t.role == "customer"), "")
        toks = [w for w in re.findall(r"[a-z]+", first.lower()) if w not in STOP and len(w) > 2]
        cnt.update(zip(toks, toks[1:]))
    top = cnt.most_common(20)
    fig, ax = plt.subplots(figsize=(6, 5))
    viz.barh(ax, [" ".join(b) for b, _ in top], [c for _, c in top])
    ax.set_title("Top word pairs in the customer's opening turn")
    viz.save(fig, d / "03_opening_bigrams.png")

    # context-window check
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(df["approx_tokens"], bins=30, color=viz.SERIES[0], edgecolor="white", linewidth=0.6)
    ax.set_title("Approx. tokens per conversation (context-window check)")
    ax.set_xlabel("tokens (chars / 4)")
    viz.save(fig, d / "04_tokens.png")
    log.info("EDA written to %s", d)


def attach_labels(cfg: dict, df: pd.DataFrame, clean_dir: Path) -> None:
    path = ROOT / cfg["paths"]["labels"]
    if not path.exists():
        log.warning("labels file not found (%s) - skipping dev/test split. Download step in README.", path)
        return
    lab = pd.read_parquet(path)
    lab["text_key"] = lab["conversation"].map(text_key)
    lab = lab.drop_duplicates("text_key")
    cols = ["issue_area", "issue_category", "issue_sub_category", "customer_sentiment",
            "product_category", "product_sub_category", "issue_complexity", "agent_experience_level"]
    j = df[["conv_id", "text_key"]].merge(lab[["text_key"] + cols], on="text_key", how="left")
    # fallback for conversations whose text differs slightly: match on the first 300 normalised characters
    miss = j["issue_area"].isna()
    if miss.any():
        lab["_pre"] = lab["conversation"].map(lambda t: text_norm(t)[:300])
        pre = df.set_index("conv_id")["conversation"].map(lambda t: text_norm(t)[:300])
        lab_u = lab.drop_duplicates("_pre").set_index("_pre")
        for i in j.index[miss]:
            p = pre[j.at[i, "conv_id"]]
            if p in lab_u.index:
                j.loc[i, cols] = lab_u.loc[p, cols].values
        log.info("prefix fallback matched %d of %d", int(miss.sum() - j["issue_area"].isna().sum()), int(miss.sum()))
    matched = j["issue_area"].notna()
    log.info("labels matched for %d / %d conversations", matched.sum(), len(j))
    j = j.loc[matched].copy()
    # stratified dev split by issue_area
    rng = np.random.default_rng(cfg["seed"])
    n_dev = cfg["split"]["dev_size"]
    dev_ids = []
    for area, g in j.groupby("issue_area"):
        k = max(1, round(n_dev * len(g) / len(j)))
        dev_ids += rng.choice(g["conv_id"].values, size=min(k, len(g)), replace=False).tolist()
    j["split"] = np.where(j["conv_id"].isin(dev_ids), "dev", "test")
    j.drop(columns=["text_key"]).to_parquet(clean_dir / "labels.parquet", index=False)
    log.info("split: %s", j["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
