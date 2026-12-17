# Repo Guide: every file, parameter and decision

This guide explains the whole repository at the level an interviewer can ask about: what each file does,
every parameter, every formula, **why** each choice was made, what alternatives were rejected, and the known
weak points. It matches repo **v0.4**.

---

## 0. The big picture in one diagram

```
data/raw/converted_chat.xlsx  (1,000 raw transcripts, 1 column)
        │
        ▼  01_clean_eda.py  ── NO LLM ───────────────────────────────────────────────┐
  parse → clean → mask PII → rule-based features → EDA charts                        │
        │                                                                             │
        ▼  outputs/clean/conversations.parquet (997 rows)        outputs/clean/labels.parquet
        │                                                        (original labels + dev/test split,
        │                                                         EVALUATION ONLY, separate file)
        ▼  02_check_env.py   is Ollama local? are models there? does JSON output work?
        ▼  03_bakeoff.py     DEV split (60): same prompt for every model -> metrics -> decision rule
        ▼  04_analyze.py     ALL 997, chosen model: 1 structured call per conversation
        │                    -> summary, request type, sentiment x3, resolution, escalation, rubric
        ▼  05_topics.py      embed summaries -> UMAP -> HDBSCAN -> LLM names -> main topics -> assign
        ▼  06_score.py       Quality + Outcome + Efficiency -> composite 0-100 (+ robustness checks)
        ▼  07_insights.py    topic tables, fix-first list, automation matrix, behaviour, results.xlsx
        ▼  08_evaluate.py    TEST split: accuracy vs original labels, taxonomy alignment, validity, audit
```

**Three principles run through everything:**
1. **Locality:** every model call goes to `localhost`. The code refuses anything else.
2. **No leakage:** labels never enter the pipeline. Tuning happens on dev; test is used once.
3. **Explainability:** every number in the report is produced by a script and saved under `outputs/`.

---

## 1. Folder structure

```
chatbot-conv-analysis/
├── CLAUDE.md               brief for Claude Code (rules, facts, run order)
├── README.md               setup + run order
├── config.yaml             ALL parameters in one place
├── requirements.txt        Python dependencies
├── data/raw/               the bank's file
├── data/labels/            original public labels (downloaded by 00_get_labels.py)
├── prompts/                every prompt as a plain text file (versioned, shown verbatim in the deck)
├── src/                    reusable modules (parse, PII, features, LLM client, tasks, metrics, charts)
├── scripts/                one script per stage, numbered in run order
├── tests/mock_ollama.py    fake Ollama server for testing without a model
└── outputs/                everything the scripts produce, one folder per stage
```

**Why split `src/` and `scripts/`?** `src/` holds logic used in several places (e.g. `parse.py` is used by
cleaning and features). `scripts/` holds the stage order. It is the standard research-code layout: modules
are importable and testable, and scripts are thin.

**Why one `config.yaml`?** A run is fully described by one file. Change the model or a weight there, never in
code. That is reproducibility.

---

## 2. `config.yaml`: every parameter

| Key | Value | Why |
|---|---|---|
| `paths.raw_data` | `data/raw/converted_chat.xlsx` | The bank's input. |
| `paths.labels` | `data/labels/nebulabyte_train.parquet` | Optional; evaluation only. |
| `seed` | `42` | Fixes every random step (split, UMAP, bootstrap, LLM sampling) so runs repeat exactly. |
| `split.dev_size` | `60` | Bake-off set. Small to fit the 4-hour budget; the cost is wider confidence intervals, so we report them. |
| `llm.host` | `http://localhost:11434` | Ollama's default local port. |
| `llm.model` | set after the bake-off | The "deployed" model. |
| `llm.candidates` | `qwen3.5:4b, gemma4:e4b, qwen3.5:9b` | Recent open-weight multilingual models that fit 16 GB. Fastest first, so a slow download only costs the last one. |
| `llm.max_full_run_hours` | `1.5` | Speed gate written down before the bake-off: a model that cannot finish 997 conversations in time is disqualified. |
| `llm.temperature` | `0.0` | Greedy decoding: the most likely token every time. Classification needs consistency, not creativity. |
| `llm.seed` | `42` | Extra determinism. |
| `llm.num_ctx` | `4096` | Context window in tokens. Longest conversation ≈ 1.4k + prompt ≈ 0.9k + output ≈ 0.2k = 2.5k < 4k. Smaller context = less memory per parallel request. |
| `llm.max_retries` | `3` | Retry on invalid JSON or network error, with a growing wait (1 s, 2 s, 3 s). |
| `llm.timeout_s` | `300` | One call may take at most 5 minutes before it counts as failed. |
| `llm.workers` | `4` | Requests sent at the same time. Works only if Ollama runs with `OLLAMA_NUM_PARALLEL=4`. Generation on Apple Silicon is limited by memory bandwidth, so batching several requests raises total throughput. |
| `llm.think` | `false` | Qwen 3.5 and Gemma 4 can "think" (write hidden reasoning first). That costs many tokens and time, and labelling does not need it. |
| `embedding.model` | `bge-m3` | Multilingual embedding model, including Mongolian, so it carries over to the bank's real data. 1024-dimensional, runs in Ollama. |
| `topics.umap_neighbors` | `15` | UMAP's balance between local and global structure. 15 is the library default and works well for about 1k points. |
| `topics.umap_components` | `5` | Reduce 1024-d to 5-d before clustering. Density clustering fails in very high dimensions because all distances become similar. 5 is the BERTopic default. |
| `topics.min_cluster_size` | `12` | Smallest group that counts as a topic (about 1.2% of 997). Smaller gives many tiny, noisy topics; bigger merges real ones. |
| `topics.min_samples` | `5` | How conservative HDBSCAN is. Higher means more points labelled noise. |
| `topics.classify_method` | `embed` | Assign topics from clusters, with no extra LLM calls. `llm` is the slower alternative. |
| `prompt_version` | `v1` | Which `prompts/analysis_v*.txt` to use. |
| `scoring.weights` | `0.5 / 0.3 / 0.2` | Quality / Outcome / Efficiency. Justified in §6.6 and tested in the sensitivity analysis. |

---

## 3. `src/`: the modules

### 3.1 `common.py`: shared helpers
- `ROOT`: repo root, so scripts work from any folder.
- `load_config()`: reads `config.yaml`.
- `out_dir(cfg, "stage")`: returns `outputs/stage/` and creates it if missing.
- `text_key(text)`: **join key** between the bank's file and the original labels. It collapses all
  whitespace, lower-cases, then takes the first 16 hex characters of the SHA-1 hash. Why not join by row
  number? Row order could differ between files; matching on content is safe. Why normalise whitespace?
  The Excel conversion may change line breaks (`\n\n` vs `\n`).
- `read_jsonl / append_jsonl`: JSON Lines, one JSON object per line. Appending one line per result is what
  makes runs **resumable**.
- `safe_name("qwen3.5:4b")` → `qwen3.5_4b`, because `:` is not allowed in some folder names.

### 3.2 `parse.py`: from raw text to turns (Stage 3)
A raw transcript is one string. Parsing walks it line by line, applying 3 rules in order:

1. **Event line.** The whole line is inside `( )` or `[ ]`, e.g. `(Customer is put on hold)`.
   Regex `EVENT_RE = ^\s*[\(\[](.+?)[\)\]]\s*$`. Stored in `events`, not as speech.
2. **Speaker line.** Regex `SPEAKER_RE = ^\s*([A-Za-z][A-Za-z .&'-]{0,40}?)\s*:\s*(.*)$`, meaning a label of
   up to 41 letters, spaces or `.&'-`, then a colon. The label must also pass `normalise_role()`, so a
   line like `Note: ...` is not taken as a speaker.
3. **Anything else** is a wrapped continuation of the previous turn.

`normalise_role(label)` → `customer | agent | staff_other | None`:
- `customer`: exact `customer / client / caller / user`.
- `agent`: exact `agent / junior agent` (the primary agent).
- `staff_other`: the label contains a staff keyword (`agent, team, supervisor, manager, specialist,
  representative, member, executive, technician, department, support, staff, rep`), e.g. *Senior Agent*,
  *Returns and Exchanges team*.
- `None`: not a speaker.

**Inline events.** Text in brackets *inside* a turn that contains a space, e.g. `Sure. (pause for a moment)
Let me check.`, also counts as an event. The "contains a space" rule exists because single-word brackets are
usually not events: `Oven Toaster Grill (OTG)` and `(555) 123-4567` were wrongly caught before this fix.

`to_prompt_text()` rebuilds a clean transcript for the LLM: `Customer:`, `Agent:`, and `Staff (Supervisor):`
for other staff, so the model can see escalations.

Data result: **0 unparsed lines** across 997 conversations, meaning every line was assigned.

### 3.3 `pii.py`: masking personal data (Stage 3)
Runs **before** any model sees the text. Patterns are applied in this order, specific before general:

| Tag | Pattern idea | Example |
|---|---|---|
| `[EMAIL]` | `x@y.z` | john@email.com |
| `[CARD]` | 4 groups of 4 digits | 1234 5678 9012 3456 |
| `[MN_REGISTER]` | 2 Cyrillic capitals + 8 digits | ОР99112233 (Mongolian civil register no., ready for the bank's real data) |
| `[ORDER_ID]` | 2–3 capitals + 5+ digits, or `#` + 5+ digits | BB123456789, #789012 |
| `[NUMBER → context tag]` | 7+ digit number, not a date | see below |
| `[NAME]` | the capitalised word after "my name is" / "this is" | My name is [NAME] |

**Context-aware numbers.** A bare number such as `1234567890` could be a phone, an account or an order.
`_number()` looks at the 40 characters **before** it: `account/ifsc/iban` → `[ACCOUNT_NO]`, `card` → `[CARD]`,
`order/tracking/reference/ticket/isbn/invoice` → `[ORDER_ID]`, `phone/mobile/contact/call/number is` →
`[PHONE]`, otherwise `[NUMBER]`. Numbers with fewer than 7 digits are left alone (prices, quantities), as are
dates like `2021-07-15`.

Result: 386 emails, 133 phones, 606 order IDs, 23 account numbers, 3 cards and 1,288 names masked.
**Business finding:** customers read out card numbers (3 conversations) and bank-account numbers (23) to the
agent, a PCI-DSS compliance risk (PCI-DSS is the card industry's data-security standard).

**Known limitation:** names are masked only in self-introductions. A "Thanks, John" later in the call stays.
Full name masking needs NER (named-entity recognition, e.g. spaCy), listed as future work.

### 3.4 `features.py`: rule-based metrics (no LLM)
Per conversation:

| Feature | Definition | Used in |
|---|---|---|
| `n_turns`, `n_customer_turns`, `n_staff_turns` | turn counts | EDA, Efficiency |
| `words_total / customer / staff` | word counts | EDA |
| `staff_talk_ratio` | staff words ÷ all words | EDA (median 0.71: agents talk 70% of the time) |
| `first_speaker` | who opens | behaviour |
| `n_events` | bracketed events | EDA |
| `n_hold_signals` | events + staff phrases matching `hold / place you on / put you on / wait / pause / moment` | **proxy for waiting time** (no timestamps), Efficiency |
| `n_staff_roles` | distinct staff labels | handoff |
| `handoff` | 1 if ≥2 distinct staff labels | escalation (rule-based), Efficiency |
| `transfer_mentions` | "transfer / escalate / connect you / supervisor / specialist" | diagnostics |
| `apologies` | "sorry / apologise / inconvenience" from staff | diagnostics |
| `id_requests` | staff asks for "order number / email address / account details" | diagnostics |
| `followup_promised` | "within N days", "follow up", "get back to you" | behaviour (41% of calls) |
| `customer_questions` | `?` in customer turns | behaviour |
| `customer_thanks`, `customer_last_turn_thanks` | gratitude markers | diagnostics |

**Why rule-based features at all?** They are free, exact and explainable, and they **cross-check the LLM**:
for example, the LLM's `escalated` is compared with rule-based `handoff`.
**Weak points:** `moment` and `wait` also match phrases like "just a moment". `handoff` counts *Agent* plus
*Junior Agent* as two people. Both are noisy proxies, and we say so.

### 3.5 `llm.py`: the local LLM client (Stage 2)
`LocalLLM.__init__`
- **Locality guard:** if the host is not `localhost / 127.0.0.1 / ::1 / 0.0.0.0`, it raises an error. The
  rule "no data to external servers" is enforced by code, not just promised.

`chat_json(system, user, schema)`: one call to Ollama's `/api/chat` with:
```json
{"model": "...", "stream": false, "format": <JSON Schema>, "think": false, "keep_alive": "30m",
 "options": {"temperature": 0, "seed": 42, "num_ctx": 4096},
 "messages": [{"role": "system", ...}, {"role": "user", ...}]}
```
- `format: <schema>` = **structured output / constrained decoding.** Ollama only lets the model produce
  tokens that keep the JSON valid against the schema, so enum fields can only take allowed values. This
  removes the classic "the LLM wrote *Neutral-ish*" cleanup problem.
- `keep_alive: 30m` keeps the model loaded in memory between calls (loading takes seconds).
- `think` fallback: if a model rejects the `think` parameter (HTTP 400 mentioning "think"), it is dropped
  and the call is retried.
- **Validation and retry:** parse the JSON → validate with `jsonschema` → if anything fails, wait
  1 s × attempt and retry, up to 3 attempts.
- It returns the output plus diagnostics: `ok, error, attempts, latency_s, prompt_tokens, eval_tokens`.

`embed(texts, model)` calls `/api/embed` in batches of 32.

`run_task(llm, items, build, schema, out_path, workers)`: the workhorse.
1. Reads `out_path` (JSONL) and treats every item with `ok: true` as **done**.
2. Runs only the rest, with `workers` threads in parallel.
3. Appends each result **immediately** (with a timestamp `ts`), so a crash loses at most the calls in progress.
4. Failed items are logged; **re-running the script retries only those.**

`run_stats(out_path)`: computes reliability and speed from the log:
- `valid_json_first_pass`: share of items whose *first* logged attempt succeeded. This is the bake-off gate.
- `latency_median_s / p90`: time of a single call.
- `wall_s_per_item`: (last timestamp − first) ÷ (n − 1), the **real throughput including parallelism**,
  used to estimate full-run time.

### 3.6 `tasks.py`: prompts and output schemas
**The analysis schema, in generation order:**
```
issue_summary          string ≤160 chars
request_type           enum: information_request | transaction_request | problem_report | complaint
sentiment_start        enum: frustrated | negative | neutral | positive
sentiment_end          enum
sentiment_overall      enum
resolution             enum: resolved | pending_follow_up | unresolved
escalated              boolean
quality_rationale      string ≤300 chars
score_resolution       integer 1-5
score_accuracy         integer 1-5
score_empathy          integer 1-5
score_clarity          integer 1-5
customer_effort        integer 1-5
```
**Why this order matters:** LLMs generate left to right, and each field is conditioned on the ones before.
- `issue_summary` comes first, so the model has "read and understood" the problem before labelling it.
- `quality_rationale` comes **before** the scores: reason first, then rate. This is a light form of
  chain-of-thought (Wei et al., 2022) and tends to give more consistent judge scores.
- `additionalProperties: false` means no extra fields.

**Why 4 sentiment classes, including "frustrated"?** It matches the original label set, so we can evaluate,
and it is the CX-relevant split: *frustrated* (angry, at risk of leaving) needs different handling from
*negative* (disappointed but calm).

The other tasks:
- `classify_schema(labels)`: `{"label": enum[...]}` for closed-set classification.
- `NAME_SCHEMA`: `{name ≤60, description ≤200}` for naming clusters.
- `group_schema`: list of 4–10 main topics, each with `sub_topic_ids`.

Prompts are loaded from `prompts/*.txt`, not hard-coded, so they are versioned and can be shown verbatim in the deck.

### 3.7 `metrics.py`: evaluation maths
- **Accuracy** = correct ÷ all. Misleading with imbalanced classes: if 60% of labels are "neutral", always
  answering "neutral" scores 60%.
- **Macro-F1** = F1 per class (harmonic mean of precision and recall), then a plain average over classes.
  Every class counts equally, so rare classes such as *positive* matter. **This is our main metric.**
- **Weighted-F1** = F1 averaged by class size (reported for completeness).
- **Cohen's κ (kappa)** = agreement corrected for chance: κ = (p_o − p_e) / (1 − p_e). Interpretation
  (Landis & Koch, 1977): 0.21–0.40 fair, 0.41–0.60 moderate, 0.61–0.80 substantial, >0.80 almost perfect.
- **Bootstrap 95% CI** (Efron, 1979): resample the dev set with replacement 1,000 times, recompute macro-F1
  each time, and take the 2.5th and 97.5th percentiles. With only 60 dev items a single number is noisy, and
  the CI shows *how* noisy. If two models' CIs overlap heavily, the difference may be luck.
- `plot_confusion`: row-normalised confusion matrix, showing for each true class where the predictions went.

### 3.8 `viz.py`: one chart style
A validated colour-blind-safe categorical palette (8 hues in fixed order), recessive grey axes, no top or
right spines, sentiment colours on a red → grey → blue scale with **grey for neutral** (never a hue in the
middle of a diverging scale).

---

## 4. `prompts/`: what the model is told

### `analysis_v1.txt` (main prompt, ~460 words)
Structure: role → general rules → one numbered section per output field, each with **definitions**.
Key sentences and why they are there:
- *"Base every judgement only on what is written."* Reduces hallucinated facts.
- *"Ignore the masks."* Stops `[EMAIL]` from confusing the model.
- *"Judge ONLY the CUSTOMER's words... A routine 'thank you' is NOT by itself positive."* This is the most
  important sentiment instruction. Without it, agent politeness and closing pleasantries push everything
  toward positive.
- Each 1–5 score has **anchors** (what 5, 3 and 1 mean). Unanchored scales drift; anchors make the judge
  more consistent (a standard LLM-as-judge practice; Zheng et al., 2023).
- *"Use the full scale; 3 means adequate."* LLM judges tend to give 4–5 to everything (leniency bias).

### `analysis_v2.txt`
v1 plus two **short, invented** worked examples (one frustrated customer with a pending outcome, one smooth
return). They are invented rather than taken from the data, so there is no leakage of dev or test
conversations into the prompt. It is used only for the optional prompt ablation on the winning model.

### `classify_v1.txt`
Pick exactly one category from the list, copy the name exactly. The enum also enforces it.

### `name_cluster_v1.txt`
Name the **shared need**, 2–5 words, in business language. Example given: "Refund Status Inquiry".

### `group_topics_v1.txt`
Group sub-topics into 5–8 mutually exclusive main topics by **customer need, not product**.

---

## 5. `scripts/`: stage by stage

### 00 `00_get_labels.py`
Downloads the public original dataset through Hugging Face's `datasets-server` rows API: 10 pages × 100 rows,
retrying up to 5 times with back-off, no login needed. Saves
`data/labels/nebulabyte_train.parquet` with 11 columns. **Evaluation use only.**

### 01 `01_clean_eda.py`: Stage 1 (Cleaning + EDA) and Stage 3 (Preprocessing)
**Cleaning steps, in order (each removal is logged in `data_quality.json` with its reason):**
1. Check that the file has exactly the column `conversation`.
2. Normalise line endings and strip spaces; drop empty rows (none found).
3. Parse every conversation and compute features.
4. **Drop truncated fragments:** fewer than 4 turns, or no customer turn. This removes rows 196, 296 and 771,
   each only `"Agent: You're welcome, Jane. Have a great day!"`. These three were also the "duplicates" seen
   in the first look.
5. Drop exact duplicates by `text_key` (none left after step 4).
6. Mask PII → `text_masked`. Record per-conversation `pii_card` and `pii_account`.
7. `conv_id = "C" + row number` (e.g. `C0042`). The ID comes from the original row, so you can always trace
   back to the Excel file.
8. `approx_tokens` = characters ÷ 4 (a common rule of thumb for English), used for the context-window check.

**EDA outputs** (`outputs/eda/`):
- `01_length_distributions.png`: turns (median 17), words (median 334), staff share of words (median 0.71).
- `02_structure.png`: who opens (agent 75%, customer 25%), hold signals, distinct staff (handoff 7.5%).
- `03_opening_bigrams.png`: top word pairs in the customer's **first** turn, which states the problem. An
  early, model-free view of topics.
- `04_tokens.png`: tokens per conversation (max ≈ 1.4k), which justifies `num_ctx 4096` and no chunking.
- `eda_summary.json`: all the numbers.

**Label attachment** (only if the labels file exists): join by `text_key` → expect "997 / 997 matched" →
**stratified dev split**. For each issue area, take `round(60 × area share)` conversations at random
(seed 42), so the dev set has the same area mix as the whole dataset. The rest is test (~937). This is saved
to `outputs/clean/labels.parquet`, **separate** from the conversations, so no pipeline step reads labels by
accident.

### 02 `02_check_env.py`: Stage 2
1. `GET /api/version`: is Ollama running?
2. `GET /api/tags`: are all candidates and `bge-m3` pulled? If not, it prints the exact `ollama pull` command.
3. For each candidate: one **warm-up** call (loads the model into memory), then one **timed** call on a real
   conversation. It prints the JSON so you can see what the model produces.
4. One embedding call → checks the dimension (1024 for bge-m3).
5. Saves `outputs/env/environment.json` (machine, Ollama version, models, latencies). This goes in the
   deck's "environment" slide.

### 03 `03_bakeoff.py`: model selection on DEV
For each model (× prompt version):
1. **Analysis call** on the 60 dev conversations (same prompt for all models).
2. **Topic benchmark:** the model classifies **its own issue summary** into the 6 original area *names*
   (no definitions given). This tests the real pipeline: if the summary is poor, the classification fails too.
3. Metrics: sentiment macro-F1 (overall, with CI), κ, start-sentiment F1 (diagnostic), area macro-F1 (with
   CI), JSON validity, latency, wall time per conversation, estimated full-run hours, licence.
4. Confusion matrices per model in `outputs/bakeoff/<model>/<prompt>/`.

**Decision rule (written before running):**
1. Gates: valid JSON on first pass ≥ 98% **and** estimated full run ≤ 1.5 h.
2. Rank by `main_score = (sentiment macro-F1 + area macro-F1) / 2`.
3. If the second-best is within 0.02, pick the faster one. A 0.02 gap is well inside the bootstrap noise
   of 60 items.

Results accumulate in `results.csv` (a later ablation run adds rows) and the choice goes to `decision.json`.
**Why pre-register the rule?** Choosing the criteria after seeing results ("garden of forking paths") makes
any winner look justified. Fixing the rule first is honest and reviewers recognise it.
**Licences:** Qwen is Apache-2.0. Gemma uses Google's Gemma Terms (commercial use allowed, with a usage
policy). A bank's legal team will ask.

### 04 `04_analyze.py`: Stage 4 (the "deployed model" run)
- Runs the analysis call on **all 997** conversations with `llm.model` and `prompt_version`. **No labels read.**
- **Seeding trick:** if the bake-off already ran this exact model and prompt on the dev set, those results
  are copied in first. Same model + prompt + seed + temperature 0 gives the same outputs, so 60 calls are saved.
- Output: `outputs/analysis/analysis.parquet` (one row per conversation, all 13 fields + model + prompt
  version) and `run_stats.json`.
- **Why one combined call instead of separate calls per task?** Time: one call ≈ half the cost of two.
  **Trade-off:** a possible *halo effect*, where one judgement (e.g. "unresolved") colours others (e.g. a
  lower empathy score). Listed as a limitation. With more time we would run separate calls and compare.

### 05 `05_topics.py`: Stage 5 (Main & Sub-topic = Discovery → Taxonomy → Assignment)
**A. Discovery (`python scripts/05_topics.py`)**
1. **Embed issue summaries** with bge-m3 (cached in `embeddings.npy`). *Why summaries, not raw transcripts?*
   88% of transcripts contain "Thank you for calling/contacting BrownBox…" in their first lines (97% mention BrownBox), and long
   transcripts share politeness phrases. Embeddings of raw text would group by **script and template**,
   not by **problem**. The summary keeps only the problem.
2. **L2-normalise** the vectors, so dot product = cosine similarity.
3. **UMAP → 5 dimensions** (`metric=cosine, min_dist=0.0`). `min_dist=0` packs similar points tightly,
   which helps density clustering (BERTopic's recipe). A second **2-d UMAP** (`min_dist=0.1`) is only for the map chart.
4. **HDBSCAN** (`min_cluster_size=12, min_samples=5`): density-based clustering. *Why not k-means?* k-means
   needs the number of topics in advance, assumes round clusters of similar size, and forces every point
   into a cluster. HDBSCAN finds the number itself, handles uneven sizes, and labels outliers as **noise**
   (−1) instead of forcing them. (scikit-learn ≥ 1.3 ships it.)
5. For each cluster: the **12 most central** summaries (highest similarity to the cluster mean) go to the
   LLM, which **names** it and writes a description. That gives the sub-topics.
6. **c-TF-IDF keywords** per cluster (BERTopic-style): words frequent in this cluster but rare overall,
   `score = (count in cluster / cluster size) × log(1 + N_docs / doc frequency)`. They make the LLM's naming
   auditable: if the keywords say "refund, bank, days" and the name says "Login Issues", something is wrong.
7. Duplicate names get a suffix ("… (2)") so labels stay unique.
8. One LLM call **groups** sub-topics into 5–8 **main topics**. The code checks every sub-topic is used
   exactly once; leftovers go to "Other / Unassigned".
9. Writes **`taxonomy_draft.yaml`**: main topic → sub-topics with `cluster_ids`, size, keywords and 3 examples.

**B. Human review.** Open the draft, rename, or merge two sub-topics by combining their `cluster_ids`
lists. Save as `taxonomy.yaml`. `--accept-draft` skips the review.
*Why a human step?* An unsupervised taxonomy needs a domain check; "human in the loop" for a business
taxonomy is standard and shows judgement.

**C. Assignment (`--classify`, default method `embed`)**
- A conversation in a cluster gets that cluster's sub-topic (`assigned_by = cluster`).
- A **noise** point gets the sub-topic whose **centroid** is most similar (`assigned_by = nearest_centroid`,
  with its `similarity` stored, so low-similarity assignments can be filtered or reviewed).
- Main topic = the parent of the sub-topic, so the hierarchy is always consistent.
- Alternative `classify_method: llm`: an enum-constrained LLM picks the sub-topic from the summary
  (more flexible, about 35 minutes more).

Outputs: `topics.parquet`, `main_topics.png`, `sub_topics.png`, `topic_map.png`.

### 06 `06_score.py`: Stage 6 (Quality & Performance Scoring)
**Formulas**
```
Quality    = (mean(score_resolution, score_accuracy, score_empathy, score_clarity) − 1) / 4     ∈ [0,1]
Outcome    = 0.6 × RES[resolution] + 0.4 × SENT[sentiment_end]                                 ∈ [0,1]
             RES:  resolved 1.0 | pending_follow_up 0.6 | unresolved 0.0
             SENT: frustrated 0.0 | negative 0.25 | neutral 0.6 | positive 1.0
Efficiency = clip( 1 − (pct_rank(customer_turns) + pct_rank(hold_signals)) / 2 − 0.25 × handoff , 0, 1)
Composite  = 100 × (0.5 × Quality + 0.3 × Outcome + 0.2 × Efficiency)
Bands      : ≥80 Excellent | ≥65 Good | ≥50 Needs attention | <50 Poor
```
**Why these pieces?**
- **Quality (LLM judge):** things rules cannot measure, such as empathy, accuracy and clarity.
- **Outcome:** what the customer actually got (resolution) and how they left (end sentiment). Pending
  counts 0.6 because a concrete next step is real value but not a finished outcome. Neutral counts 0.6
  because a calm, matter-of-fact ending is acceptable, not a failure.
- **Efficiency (rules only):** counting is where rules beat LLMs. Percentile ranks make turns and holds
  comparable and robust to outliers. A handoff costs 0.25 because transfers make customers repeat themselves.
- **Weights 0.5/0.3/0.2:** quality of handling is what the bank can coach, so it gets the most weight.
  Outcome matters but partly depends on policy (e.g. no refund possible). Efficiency is lowest because a
  long call that solves a complex problem is not bad.
- `customer_effort` (LLM) is **not** in the composite. It is used to **cross-check** the rule-based
  efficiency, so the same idea is not counted twice.

**Other derived fields:** `sentiment_shift` = end − start on the scale frustrated −2 / negative −1 /
neutral 0 / positive 1. `recovered` = started frustrated or negative and ended neutral or positive.
`failed` = unresolved, OR composite < 50, OR ended frustrated or negative.

**Robustness (`robustness.json`):**
- **Weight sensitivity:** recompute under 4 other weightings (equal, quality-heavy, outcome-heavy,
  efficiency-heavy). Report the Spearman rank correlation with the base ranking and the overlap of the top
  100 and bottom 100 conversations. High values mean the conclusions do not depend on our exact weights.
- **Cross-checks:** κ between LLM `escalated` and rule `handoff`; Spearman between LLM `customer_effort` and
  turns and holds; the distribution of each rubric score, to detect leniency (everything 4–5).

Charts: `score_distribution.png`, `sentiment_transition.png` (start → end matrix, the "did the agent turn
it around?" chart), `score_by_topic.png`.

### 07 `07_insights.py`: Stage 7 (Insights)
**Per topic (main and sub)**: volume, share, negative-at-start rate, negative-at-end rate, unresolved rate,
pending rate, escalation rate, average customer effort, average composite, **failure rate**,
**failed conversations**, **automation suitability**.
- **Fix-first priority = failed conversations** = volume × failure rate. It ranks problems by how many
  customers a fix would actually help. A rare topic with a 50% failure rate can matter less than a big topic at 20%.
- **Automation suitability** = share of the topic's conversations that are information or transaction
  requests, resolved, without handoff, and with customer effort ≤ 2. Repetitive, rule-based, low-risk work
  is what a chatbot can take over.

Charts: `01_sentiment_overview` (start / overall / end), `02_behaviour` (score by hold count, score by
request type), `03_sentiment_by_topic` (start and end, **same topic order** on both panels),
`04_priority_subtopics` (fix-first list), `05_automation_matrix` (volume × suitability, top-right =
"automate first").
**Deliverable:** `outputs/results/conversation_results.xlsx`, with sheets `conversations` (one row per
conversation: topics, sentiments, resolution, all scores, band, rationale), `main_topics`, `sub_topics`
and `columns`.
**`facts.json`**: every number quoted in the deck, computed here, never typed by hand.

### 08 `08_evaluate.py`: evaluation on the held-out TEST set
1. **Sentiment:** overall / start / end vs the original label: macro-F1, κ, CI, confusion matrix. Plus a
   **majority baseline** (always predicting the most common class). The model must beat it to be useful.
2. **Topic benchmark** (unless `--skip-area`): classify test summaries into the 6 original areas.
3. **Taxonomy alignment:**
   - **NMI** (normalised mutual information): how much knowing our main topic tells you about the original
     area, from 0 (nothing) to 1 (perfectly informative).
   - **ARI** (adjusted Rand index; Hubert & Arabie, 1985): pair-level agreement corrected for chance.
   - These do **not** require the same names or the same number of topics, which is exactly right for
     comparing a discovered taxonomy with a reference. Plus a heatmap of main topic × original area.
4. **Construct validity** of the score: if the score measures handling quality, it should be **higher for
   experienced agents** and **lower for complex issues**. Group means with 95% CI, Spearman correlation on
   the ordinal level, and a **Kruskal–Wallis** test (a non-parametric test of whether groups differ, used
   because scores are not normally distributed). The score never saw these labels.
5. **Blind manual audit:** 50 test conversations (30 where the model and label disagree, 20 where they
   agree). For each, two answers are shown as **A/B in random order**, so you do not know which is the
   model's. You mark A, B, both or neither. `--score-audit` computes how often the **model** was right vs
   the **label**. *Why?* The labels are GPT-3.5's *intended* sentiment, not ground truth. On disagreements
   the model is sometimes right, and this measures it without bias.

### `tests/mock_ollama.py`
A fake server that returns schema-valid random JSON and random vectors. It tests the plumbing (file I/O,
resume, schemas, metrics, charts) in seconds without a model. Its results are meaningless by design.

---

## 6. Methodology choices: alternatives and why we rejected them

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Where to run | Local Ollama | Colab or cloud GPU | The brief forbids sending data to external servers. |
| Output format | JSON Schema in `format` | Free text + regex | Guarantees valid labels and removes parsing errors. |
| Sentiment unit | Customer turns only | Whole transcript | Agent politeness inflates positivity. |
| Sentiment granularity | start / end / overall | single label | The start → end change measures the agent's effect. |
| Calls per conversation | 1 combined | 3 separate | Time budget. Halo effect noted as a limitation. |
| Topic method | LLM summary → embed → UMAP → HDBSCAN → LLM naming → human review | LDA; k-means; LLM free-text topics | LDA handles short, templated text poorly. k-means needs k and forces outliers into clusters. Free-text LLM topics are inconsistent and can't be counted. |
| Topic assignment | cluster + nearest centroid | LLM per conversation | Same quality for in-cluster points, zero extra calls. LLM option kept. |
| Scoring | hybrid: LLM rubric + rules | LLM-only score | Rules are exact for counts; mixing limits judge bias. |
| Model choice | pre-registered rule on dev | pick the best-looking model on all data | Avoids overfitting the choice and inflating reported accuracy. |
| Evaluation | held-out test + blind audit | report dev numbers | Dev numbers are biased by tuning; labels are imperfect. |

---

## 7. Known limitations (say them before the reviewer does)
1. **Synthetic data** (GPT-3.5 generated): conversations are formulaic and mostly polite, so scores bunch
   up and real-world variance is understated.
2. **Not a chatbot:** these are human agents. The methods transfer to chatbot logs; some insights (e.g.
   empathy) apply differently.
3. **No timestamps or user IDs:** no response time (hold signals used instead) and no repeat-contact analysis.
4. **Original labels are generator intents**, not human annotations. The audit addresses this partly.
5. **Small dev set (60):** wide confidence intervals. The bake-off decision is indicative, and CIs are shown.
6. **One combined call:** possible halo effect between fields.
7. **LLM-as-judge biases:** leniency, verbosity and position bias (Zheng et al., 2023). Mitigated by anchors,
   rationale-first, rules in the composite and cross-checks.
8. **Rule-based proxies are noisy:** hold regex, handoff label counting.
9. **PII masking is regex-based:** names only in introductions.
10. **English data:** the bank's real data will be Mongolian. We chose multilingual models (Qwen 3.5,
    Gemma 4, bge-m3) and a Mongolian register-number mask; a Mongolian gold set is the next step.

---

## 8. Likely interview questions, with short answers
- **"Why not just use GPT-4 or Claude? It's more accurate."** The brief requires local processing. For
  a bank this is about data residency and control. Also, cost per conversation is near zero locally.
- **"How do you know the sentiment is right?"** Macro-F1 and κ against the original labels on a held-out test
  set, a majority baseline, bootstrap CIs, and a blind manual audit for cases where the label may be wrong.
- **"How did you pick the number of topics?"** We didn't fix it. HDBSCAN finds dense groups;
  `min_cluster_size` sets the smallest topic worth naming. NMI vs the original areas checks that the
  structure is real.
- **"Isn't using the original labels cheating?"** They were used only to select the model (dev) and to
  evaluate (test), never as input. This is disclosed. In production at the bank, the equivalent is a small
  human-labelled gold set.
- **"Why these score weights?"** They reflect what the bank can coach. The sensitivity analysis shows the
  rankings barely change under 4 other weightings (quote the Spearman values from `robustness.json`).
- **"What would you do with real bank data?"** A Mongolian gold set of about 200 chats, a check of model
  quality in Mongolian (bge-m3 and Qwen 3.5 are multilingual), NER-based name masking, monitoring of topic
  and sentiment drift, monthly audits, and routing low-confidence cases to humans.
- **"How does it scale?"** It is stateless per conversation, so it can run in parallel. On a bank GPU
  server with vLLM, thousands of conversations per hour; cost is electricity.

---

## 9. References
- Tukey, J. W. (1977). *Exploratory Data Analysis.* Addison-Wesley.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement.*
- Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics.*
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics.*
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification.*
- Campello, R., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD.*
- McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection. *arXiv:1802.03426.*
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794.*
- Chen, J. et al. (2024). BGE M3-Embedding: Multi-lingual, multi-functionality, multi-granularity text embeddings. *arXiv:2402.03216.*
- Wei, J. et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS.*
- Zheng, L. et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets & Benchmarks.*
- Qwen Team (2025). Qwen3 Technical Report. *arXiv:2505.09388.* (Qwen 3.5 extends the family to 201 languages.)
