# CLAUDE.md: project brief for Claude Code

## What this is
Take-home assignment for an **AI Researcher role at a Mongolian bank**: "Chatbot Conversation Analysis using
Local LLM". **Deadline: 2026-12-17 15:00 (Asia/Ulaanbaatar)**, sent by email (reply-all). Target: finish the
pipeline and results on 2026-12-16 within about 4 hours. The deck is built separately in the Claude chat,
**in both English and Mongolian** (two versions from the same content).

Deliverables required by the brief:
1. Analysis results: sentiment, main/sub-topic per conversation, conversation scoring, common customer problems
   and behaviour, chatbot/agent performance, business insights and improvement proposals.
2. Slide deck (PPT): EDA charts, the local LLM used, methodology, prompts and workflow, conclusions and recommendations.
The brief's 8 stages: 1 Data Cleaning + EDA, 2 Local LLM Environment Setup, 3 Conversation Preprocessing,
4 Sentiment Analysis, 5 Main Topic & Sub-topic Analysis, 6 Conversation Scoring, 7 Conversation Insights &
Analysis, 8 Reporting.

## Hard rules (do not break)
- **All NLP/AI analysis must run on a LOCAL LLM** (Ollama on this Mac, M3 16 GB). No cloud LLM APIs, no external
  AI services, and **no data uploaded to any external server** (this rules out Colab and Kaggle notebooks too).
  `src/llm.py` refuses non-localhost hosts; keep it that way.
- Do not use Claude (or any cloud model) to produce labels, sentiments, topics or scores. Claude may write and
  debug code only.
- **The original public labels are for EVALUATION ONLY.** They are stored in `outputs/clean/labels.parquet`,
  separate from everything else. Never feed them into prompts, topic discovery or scoring.
- Tune on the **dev** split only. The **test** split is evaluated once, at the end (`08_evaluate.py`).
- In the model bake-off, every model gets the **same prompt**. Prompt changes are tested only on the winner.

## Data facts (from Step 0 / EDA)
- `data/raw/converted_chat.xlsx`: 1,000 rows, one column `conversation`. It is English, not Mongolian.
- It is the public synthetic dataset `NebulaByte/E-Commerce_Customer_Support_Conversations` (generated with
  gpt-3.5-turbo, fictional "BrownBox" e-commerce **phone call-centre** transcripts) with its labels stripped.
  Original labels: issue_area (6), issue_category (40), issue_sub_category (109), customer_sentiment
  (frustrated / negative / neutral / positive), product_category, issue_complexity (less / medium / high),
  agent_experience_level. `scripts/00_get_labels.py` downloads them.
- It is human agents, **not a chatbot**: say so in the report.
- 3 truncated fragments are removed (rows 196, 296, 771), leaving **997 conversations**.
- No conversation ID, user ID or timestamps: response time cannot be computed (hold/wait signals are used as a
  proxy) and repeat contacts cannot be measured.
- ~930 stage-direction lines such as "(Customer is put on hold...)"; extra staff roles (Supervisor, Specialist,
  other teams): a handoff is 2+ distinct staff members (~7.5%).
- Median 17 turns, ~500 tokens, max ~1.4k tokens, so no chunking is needed.
- PII is masked before any model sees the text. Customers read out card numbers (3 conversations) and bank-account
  numbers (23): a compliance (PCI-DSS) finding for the recommendations.

## Key design decisions (why)
- One structured-output call per conversation (`prompts/analysis_v1.txt`, schema in `src/tasks.py`): issue
  summary, request type, customer-only sentiment (start / end / overall), resolution, escalation, and a rubric
  (rationale before scores). JSON Schema in Ollama's `format`, temperature 0, seed 42, `think: false`,
  validate and retry. One call instead of several to fit the time budget; the trade-off (halo effect) is
  stated as a limitation.
- Sentiment is judged only on the customer's words, because staff are always polite.
- Model selection: candidates qwen3.5:4b, gemma4:e4b, qwen3.5:9b on 60 dev conversations. Decision rule fixed
  in advance: JSON validity >= 98% and full run <= 1.5 h, then the best mean macro-F1 of (sentiment, issue
  area); a model within 0.02 of the best wins if it is faster.
- Topics: embed the LLM issue summaries (bge-m3) -> UMAP (5-d) -> HDBSCAN -> LLM names the clusters
  (sub-topics) -> LLM groups them into main topics -> human review -> assignment by cluster or nearest
  centroid. Summaries are used, not raw text, because every transcript opens with the same greeting.
  Evaluated by NMI/ARI against the original areas.
- Score (0-100) = 0.5 Quality (LLM rubric) + 0.3 Outcome (resolution + end sentiment) + 0.2 Efficiency
  (rule-based: turns, holds, handoff). Checked with a weight-sensitivity test and construct validity
  (the score vs agent experience and complexity).
- Priority = number of failed conversations per sub-topic. A conversation fails if it is unresolved, scores
  under 50, or the customer ends negative.

## Run order and time budget (M3 16 GB)
```
# terminal 1 (quit the Ollama menu-bar app first):  OLLAMA_NUM_PARALLEL=4 ollama serve
source .venv/bin/activate
python scripts/00_get_labels.py && python scripts/01_clean_eda.py   # "labels matched 997/997"
python scripts/02_check_env.py                                       # every model returns valid JSON
caffeinate -i python scripts/03_bakeoff.py                           # ~20-30 min
#   set llm.model in config.yaml from outputs/bakeoff/decision.json
caffeinate -i python scripts/04_analyze.py                           # ~45-75 min, resumable
python scripts/05_topics.py && python scripts/05_topics.py --accept-draft   # or review taxonomy_draft.yaml first
python scripts/06_score.py && python scripts/07_insights.py
python scripts/08_evaluate.py --skip-area                            # drop --skip-area if there is time (~20 min)
```
Testing without a model: `python tests/mock_ollama.py &` (results are random; plumbing only).

## When helping in this repo
- Keep the stage structure and script numbering; outputs go under `outputs/<stage>/`.
- Every number quoted in the report must come from a file in `outputs/` (e.g. `outputs/insights/facts.json`,
  `outputs/evaluation/evaluation.json`), never typed by hand.
- If a run fails part-way, re-run the same script: LLM steps resume from their JSONL logs.
