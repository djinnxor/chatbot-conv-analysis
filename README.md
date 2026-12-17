# Chatbot Conversation Analysis with a Local LLM

End-to-end pipeline for sentiment, topic discovery, conversation scoring and CX insights on
customer-support conversations. **All AI analysis runs on a local model through Ollama. No cloud
APIs are used, and no data leaves the machine.** This is enforced in code: `src/llm.py` refuses any
non-localhost model host.

## Pipeline (mapped to the assignment's 8 stages)

| Stage | Script | LLM? | Output |
|---|---|---|---|
| 1. Data Cleaning + EDA | `scripts/01_clean_eda.py` | no | `outputs/clean/`, `outputs/eda/` |
| 2. Local LLM Environment Setup | `scripts/02_check_env.py` | yes | `outputs/env/environment.json` |
| 3. Conversation Preprocessing | inside `01_clean_eda.py` (parsing, role normalisation, PII masking) | no | `outputs/clean/conversations.parquet` |
| – Model selection (dev split only) | `scripts/03_bakeoff.py` | yes | `outputs/bakeoff/` |
| 4. Sentiment Analysis (+ issue summary, resolution, rubric) | `scripts/04_analyze.py` | yes | `outputs/analysis/` |
| 5. Main Topic & Sub-topic (discovery → taxonomy → classification) | `scripts/05_topics.py` | yes | `outputs/topics/` |
| 6. Conversation Scoring | `scripts/06_score.py` | no | `outputs/scoring/` |
| 7. Insights & Analysis | `scripts/07_insights.py` | no | `outputs/insights/` |
| 8. Evaluation on held-out test split + reporting | `scripts/08_evaluate.py` | no | `outputs/evaluation/` |

## Setup (macOS, Apple Silicon, 16 GB)

```bash
# 1) Ollama (local model server): https://ollama.com/download, then:
ollama pull qwen3.5:4b && ollama pull qwen3.5:9b && ollama pull gemma4:e4b && ollama pull bge-m3

# 2) Python env
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3) Data
#    data/raw/converted_chat.xlsx                 (provided by the bank)
#    data/labels/nebulabyte_train.parquet         (optional, public original labels; evaluation only)
#    https://huggingface.co/datasets/NebulaByte/E-Commerce_Customer_Support_Conversations
```

## Run order

```bash
python scripts/00_get_labels.py       # original public labels (evaluation only), ~10 s
python scripts/01_clean_eda.py        # ~5 s
python scripts/02_check_env.py        # ~1 min, checks models + JSON output + latency
python scripts/03_bakeoff.py          # ~1 h on M3 16GB (3 models x 100 dev conversations)
#   -> read outputs/bakeoff/decision.json, set llm.model in config.yaml
python scripts/04_analyze.py          # ~2-4 h, resumable (run overnight; keep the Mac awake: `caffeinate -i python ...`)
python scripts/05_topics.py           # discovery -> review outputs/topics/taxonomy_draft.yaml -> save as taxonomy.yaml
python scripts/05_topics.py --classify
python scripts/06_score.py
python scripts/07_insights.py
python scripts/08_evaluate.py
```

Testing without a model: `python tests/mock_ollama.py &` starts a fake Ollama that returns schema-valid
random JSON, so the plumbing can be checked in seconds.

## Key design decisions

- **Masking before modelling.** Emails, phone, card, account and order numbers, self-introduced names,
  and Mongolian civil register numbers are masked before any model sees the text.
- **Structured output.** Every LLM call passes a JSON Schema to Ollama (constrained decoding, enum labels),
  validates the result, and retries on failure. Temperature 0 with a fixed seed gives reproducible runs.
- **Customer-only sentiment.** Staff are always polite, so the prompt judges only customer turns.
  We record start, end and overall sentiment; the start→end change shows the agent's effect.
- **Fair model comparison.** Same prompt for every model, a decision rule fixed before running,
  dev/test split so reported numbers are not tuned on.
- **Topics in two stages.** Unsupervised discovery (bge-m3 embeddings of LLM issue summaries → UMAP →
  HDBSCAN) proposes the taxonomy; a human reviews it; the LLM then classifies into the fixed list,
  enforced by an enum. Summaries are embedded instead of raw transcripts because every transcript
  opens with the same greeting script, which would dominate the embedding.
- **Original labels are used only for evaluation,** never as pipeline input. They are kept in a separate file.

## Morning checklist (after the overnight run)

1. `python scripts/05_topics.py` (about 5 min). Open `outputs/topics/taxonomy_draft.yaml`, fix names, merge near-duplicate
   sub-topics, save it as `taxonomy.yaml`. Then run `python scripts/05_topics.py --classify` (about 30 min).
   No time for review? Run `python scripts/05_topics.py --accept-draft` instead.
2. `python scripts/06_score.py && python scripts/07_insights.py` (seconds).
3. `python scripts/08_evaluate.py` (about 30 min of extra LLM calls; use `--skip-area` if short on time).
4. Optional (20 min): fill `outputs/evaluation/manual_audit.xlsx` (blind A/B), then `python scripts/08_evaluate.py --score-audit`.
5. Deliverable table: `outputs/results/conversation_results.xlsx`. Charts: `outputs/*/*.png`.
