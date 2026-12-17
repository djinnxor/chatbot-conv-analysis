# Study Guide: the project step by step, from the task to now

Everything explained so far, in the order the work happened. Read it top to bottom once; then use the
headings to revise. Companion file: `docs/REPO_GUIDE.md` (file-by-file code reference).

---

## Part 0. The task and how we approached it

### 0.1 What the bank asked
Analyse chatbot conversations **using only a local LLM** (no cloud APIs, no data sent to external servers),
in 8 stages: 1 Data Cleaning + EDA, 2 Local LLM Environment Setup, 3 Conversation Preprocessing,
4 Sentiment Analysis, 5 Main Topic & Sub-topic, 6 Conversation Scoring, 7 Insights & Analysis,
8 Reporting. Deliverables: analysis results + a PPT deck (EDA charts, the LLM used, methodology, prompts and
workflow, conclusions and recommendations). Deadline: 17 Dec 2026, 15:00, by reply-all email.

### 0.2 What the bank is really testing
- **Data discipline:** "local only" is a data-governance test. Every label must come from the local model.
  Claude may write code; it must never produce the labels.
- **Research quality:** whether LLM outputs are *measured*, not just produced.
- **Business sense:** whether every chart leads to a decision.
- **Communication:** a clear deck that follows their 8 stages.

### 0.3 The guiding principles
1. **Local only:** enforced in code (`src/llm.py` refuses non-localhost hosts).
2. **No leakage:** labels are used only to choose the model (dev) and to evaluate (test).
3. **Reproducible:** temperature 0, seed 42, `config.yaml`, prompts as versioned files, every number
   produced by a script.

### 0.4 Why not Colab, even just for choosing the model
The brief says data must be processed locally and not sent to external servers. Uploading even the dev
set to Colab sends data to Google's servers. The data being public doesn't change the rule: the rule tests
discipline. So everything runs on the M3 MacBook Air (16 GB) with Ollama.

---

## Part 1. Data understanding (Stage 0)

### 1.1 What the file actually is
- `converted_chat.xlsx`: **1,000 rows, one column** `conversation`, **English** (not Mongolian).
- It is the public dataset **NebulaByte/E-Commerce_Customer_Support_Conversations** (generated with
  GPT-3.5-turbo, a fictional e-shop called "BrownBox") **with its labels removed**.
- They are **phone calls with human agents**, not a chatbot. Say so in the deck; the methods transfer to
  chatbot logs.
- **No conversation ID, user ID or timestamps** → response time and repeat contacts cannot be measured.

### 1.2 Evidence that the data is synthetic and scripted
- 28 distinct order IDs across 412 mentions (`BB123456` appears 104 times); 89 emails across 386
  (`johndoe@email.com` 52 times); 34 names ("Sarah" 392 times).
- Staff phrases: "Is there anything else…" 94%, "Thank you for calling/contacting BrownBox" 90%,
  "Have a great day" 89%, "Sorry to hear…" 71%. 90% of calls end with the agent.
- No near-duplicates: the most similar pair of conversations has a median similarity of only 0.33.
  Scripts are shared, content is not.
- Customers: polite or positive words in 29% of calls, yet only 2.7% are labelled *positive*.
  → **Politeness is not positive sentiment.**

### 1.3 The original labels (used for evaluation only)
- Sentiment: neutral 552 (55%), negative 316 (32%), frustrated 105 (10.5%), **positive 27 (2.7%)**.
- Areas: Cancellations & returns 29%, Order 27%, Login & Account 15%, Shopping 12%, Warranty 10.5%,
  Shipping 7%. 40 categories, **109 sub-categories with about 9 conversations each** (too fine to rediscover).
- Complexity: less 49%, medium 43%, high 8.6%. Agent experience: junior 51%, experienced 35%,
  inexperienced 14.5%.

### 1.4 How we use the labels: dev/test split (the exam analogy)
If a student practises on the exact exam questions with the answer key, then sits that same exam, a high
score means nothing. Our labelled data and the bank's file are the **same 1,000 conversations**, so:
- **Dev (59 conversations) = practice:** choose the model and prompt here.
- **Test (~937) = final exam:** measured **once** at the end.
- **Production run (all 997, labels ignored):** "the model the bank deploys".
Stratified by issue area, so dev has the same area mix as the whole dataset.

**"Your own taxonomy":** the brief asks us to *define* topics. Copying the original 109 sub-categories
would skip the task. So we discover our own topics without labels, then **compare** them with the original
6 areas (NMI), instead of forcing a match.

---

## Part 2. Stage 1: Data Cleaning + EDA

### 2.1 What EDA is
**Exploratory Data Analysis** (Tukey, 1977): looking at the data with simple statistics and charts, **with
no model**, to test assumptions before modelling. It answers: can the data be trusted, what does it look
like, and what does that mean for the method?

### 2.2 Cleaning, step by step
| # | Step | Why | Result |
|---|---|---|---|
| 1 | Check the schema (exactly one column) | Fail loudly on a different file | ✅ |
| 2 | Normalise line endings (`\r\n` → `\n`) and spaces | Windows and Mac use different invisible line-end characters; parsing needs one | Safety step: **0 rows** had `\r`, nothing changed |
| 3 | Drop empty rows | Nothing to analyse | 0 |
| 4 | Parse into turns | Later steps need "who said what" | 0 unparsed lines |
| 5 | Drop truncated fragments (< 4 turns or no customer turn) | No customer = no sentiment or topic | **3 removed** (rows 196, 296, 771), each only "Agent: You're welcome, Jane. Have a great day!". **Logged and reported**, not silently dropped |
| 6 | Drop exact duplicates | Avoid double counting | Those 3 rows were the only duplicates; 0 left; 0 near-duplicates either |
| 7 | Create IDs (`C` + row number, e.g. `C0518`) | Join results across stages, resume after a crash, match labels, trace back to the Excel row | 997 IDs |
| 8 | Mask personal data | See 2.4 | done before any model sees the text |

**Result: 1,000 → 997 conversations.** Every removal and its reason is in `data_quality.json`.

### 2.3 Parsing in simple words
The raw cell is one long block of text. Parsing cuts it into a list of turns:
```
"Agent: Hello…\n\nCustomer: I can't log in…\n\n(Customer is put on hold)\n\nAgent: Fixed!"
→ [agent: "Hello…"], [customer: "I can't log in…"], [EVENT: hold], [agent: "Fixed!"]
```
Three rules, in order: (1) the whole line in `( )` or `[ ]` → an **event**; (2) `Label: text` where the label
is a known speaker → a **new turn**; (3) anything else → a continuation of the previous turn.
A **turn** = one uninterrupted contribution by one speaker. A call = a sequence of turns (C0000 has 13:
6 customer, 7 staff).
About 33 speaker labels (Agent, Customer, Supervisor, Senior Agent, Specialist, "Returns and Exchanges
team"…) map onto **3 roles**: customer / agent / other staff. About 930 event lines, mostly holds.
**Brackets inside a sentence** count as events only if they hold 2+ words: `(after a few moments)` is an
event, `(OTG)` or `(555) 123-4567` is not.

### 2.4 Masking personal data
**What:** replace personal data with a tag: `my email is john@x.com` → `my email is [EMAIL]`.
**Why, even locally:** Mongolia's Law on Personal Data Protection (passed 17 Dec 2021, in force since
1 May 2022; names count as personal data); outputs get shared (slides, Excel, logs); and data minimisation
(the model doesn't need an email address to judge sentiment).
**How:** regex patterns, from specific to general: email → card → Mongolian register number (2 Cyrillic
letters + 8 digits) → order ID → number with context → self-introduced name. A bare number is tagged by
the words just before it.
**Counts are produced by code, not AI:** regex is deterministic, so the same input always gives the same
count. But deterministic does not mean correct, so we **read samples to check**.
**What checking found:** of 23 `[ACCOUNT_NO]` tags, only **7 were real bank accounts**. The rest were phone
numbers or shop account numbers. **Masking still hides every number; only the tag type is a guess.**
Numbers under 7 digits are left alone (prices, years, quantities). Known gap: 6-digit order numbers like
`789101` stay visible.

**Verified compliance finding (every match read by hand):**
- **Full card numbers in 3 calls** (C0518, C0542, C0822), **all with the expiry date, one with the CVV**.
- **Bank-account numbers in 7 calls** (for refunds).
- **PCI DSS** = the card industry's data-security standard. Taking card numbers by phone is *common*,
  which is why the PCI Council publishes telephone-payment guidance. The risk is that recordings and
  transcripts store card data. Fixes: pause recording, keypad (DTMF) entry, or a secure payment link. For a
  bank chatbot: redact card numbers that customers type into the chat automatically.

### 2.5 Rule-based features (23 columns, no LLM)
Turns (total / customer / staff), words (total / customer / staff), staff share of talk, first speaker,
events, **hold signals**, number of staff roles, **handoff**, transfer mentions, apologies, ID requests,
**follow-up promised**, customer questions, customer thanks, thanks in the last turn, unparsed lines,
approximate tokens, card and account flags.
Examples: C0004 has events "put on hold", "transferred to the delivery specialist", "put on hold" → 6 hold
signals; staff = Agent + Specialist → **handoff**. "…within the next 24 hours" → follow-up promised.
"I apologize for the inconvenience" → apology. C0000: 13 turns, staff share 0.61, 3 ID requests.

**Cross-check** = measure the same thing **two independent ways** and compare: the LLM's "escalated" vs
the rule-based handoff (Cohen's κ); the LLM's customer effort vs counted turns and holds (correlation).
Agreement builds trust; disagreement shows where a method is weak.

### 2.6 EDA results
| Measure | Median (IQR) | Range |
|---|---|---|
| Turns | 17 (15–20) | 7–42 |
| Words | 334 (285–393) | 122–879 |
| Staff share of words | 71% (68–74%) | 40–85% |
| Hold signals | 3 | 0–21 |
| Tokens | 502 | max 1,358 |
Agent opens 75% of calls; handoff in 7.5%; follow-up promised in 41%. Customer turns average 12 words,
staff 26.

### 2.7 What EDA changed in the method (present this as a slide)
| Finding | Decision |
|---|---|
| Longest call ≈ 1.4k tokens | No chunking; context window 4,096 |
| No timestamps | Hold signals stand in for waiting time; response time reported as not measurable |
| No user IDs | Recommendation: log IDs |
| 88–94% share the same greeting and closing script | **Topics from LLM issue summaries, not raw text.** Whole-text vectors of a refund call and a login call look alike because ~70% of their words are script; "wants refund for broken blender" vs "cannot log in, OTP not received" are clearly different |
| Polite words 29% vs positive labels 2.7% | **Customer-only sentiment.** The prompt says a routine thank-you is not positive by itself, but real relief or satisfaction still is |
| Staff language measured as scripted (same phrases in 89–94% of calls) | Empathy and clarity scores will bunch at the top → the score also includes outcome and efficiency |
| 2.7% positive, 10.5% frustrated | **Macro-F1 + majority baseline + CIs**, not accuracy alone (see 4.4) |
| 109 sub-categories of about 9 each | Compare our main topics with the 6 areas |
| Supervisors and other teams appear | **Handoff** feature (see 2.8) |

### 2.8 Handoff, precisely
**Handoff = a second, different staff member speaks in the same call.** Not automatically bad: complex
issues *should* reach a specialist. So it's a signal, not a verdict:
- In the score: a small efficiency penalty (0.25), because customers usually have to repeat themselves.
  The weight is our design choice and open to debate.
- In the insights: handoff vs no-handoff outcomes, and the handoff rate per topic.
- For agent work: frequent handoffs on a topic mean first-line agents lack **authority** (e.g. refund
  approval) or **knowledge** → give them limited authority or add knowledge-base articles. For a chatbot:
  which intents need an early route to a human. Industry metric: first-contact resolution (FCR).

### 2.9 Stage directions, and how real systems do it
We keep holds and pauses because they are our only stand-in for waiting time. In a real bank you would
not infer them from text: **contact-centre and chat platforms log hold, transfer, queue time and message
timestamps natively**, which give real handle time, response time and FCR. **Real-time agent assist**
shows agents the wait time and live sentiment; supervisors get alerts.

### 2.10 Limitations of Stage 1
Speaker parsing relies on the "Label:" format; name masking only catches introductions (NER would fix
this); holds are a noisy stand-in ("just a moment" also counts); handoff counts *Agent* + *Junior Agent*
as two people; 6-digit order numbers stay unmasked.

---

## Part 3. Stage 2: the local LLM environment

### 3.1 What Ollama is and why we use it
Ollama is a **local model server**: install once, `ollama pull <model>`, and it answers requests at
`localhost:11434` like a cloud API, except nothing leaves the machine. It uses llama.cpp (a fast inference
engine), **4-bit quantised** models (about 4× smaller, small quality loss) and the Mac's GPU (Metal).
**Why:** one-line setup per model, runs on a Mac (vLLM mainly targets NVIDIA on Linux), forced JSON and
parallel requests built in, and an API that looks like a cloud API, so the code moves to a server later.
**Alternatives:** llama.cpp directly, **MLX** (Apple's framework, often faster on Macs), LM Studio (desktop
app), **vLLM / SGLang / TGI** (production GPU servers).

### 3.2 How companies and banks run local LLMs
Ollama is mostly for development, prototypes and small tools. Production uses **vLLM** (PagedAttention and
continuous batching; the vLLM paper reports 2–4× throughput over earlier systems), typically:
GPU servers in the bank's data centre (sometimes air-gapped) → vLLM on Kubernetes or OpenShift (KServe) →
an internal API gateway (login, logging, rate limits) → a model registry (approved versions, licence review,
validation report) → applications (analytics like ours, RAG over internal documents, agent assist) →
governance (masking, human review, drift monitoring, audit logs).
**Our repo is a laptop version of that pipeline;** moving it means swapping Ollama for vLLM.

### 3.3 How 4 parallel requests work
Ollama loads the model once; `OLLAMA_NUM_PARALLEL=4` creates 4 **slots**, each with its own **KV cache**
(the model's working memory of one conversation). Requests that arrive together are **batched**. Writing
each token requires reading all ~9 GB of weights; on a Mac that reading, not the maths, is the bottleneck.
With a batch, **one read serves 4 conversations**.
**Measured:** a single Gemma call took 15.2 s (median), but the run finished one conversation every
**3.66 s** → about **4× throughput**. Each request gets slower; the total gets much faster.

### 3.4 How many parallel requests the Mac can handle
No fixed number; two limits:
1. **Memory:** each slot needs its own KV cache, proportional to the context window. Gemma ≈ 9.5 GB of
   weights + 4 × 4,096-token caches + macOS, all within 16 GB. macOS also lets the GPU use only part of the
   unified memory by default.
2. **Diminishing returns:** past a point, slots add latency, not throughput; then a "cliff" when memory runs
   out and swapping starts.
**4 is near the sweet spot.** The right way to check is to measure 2 / 4 / 6 and watch `ollama ps` and memory
pressure. Extra requests wait in a queue (default 512).

### 3.5 How JSON is forced
**The prompt** explains what each field *means*. **The guarantee** comes from the `format` parameter: we send
our JSON Schema with every request; Ollama converts it into a **grammar** and applies **constrained
decoding**: at every step, tokens that would break the schema get **probability zero**. An enum field can
only take its allowed values. **Our own check:** `jsonschema.validate()` plus a retry.
Caveats: valid format ≠ correct content (hence evaluation); constrained decoding costs some speed.
Result: **100% valid JSON on the first try for every model.**

### 3.6 How the code refuses non-local servers
```python
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
if urlparse(self.host).hostname not in LOCAL_HOSTS and not allow_remote:
    raise RuntimeError("Refusing non-local LLM host ...")
```
All of these addresses mean "this computer". If someone puts a cloud address in `config.yaml`, the
program stops **before sending anything**. Ollama also listens only on 127.0.0.1 by default.
**What it doesn't guarantee:** it only covers our model calls. A real guarantee comes from the **network**
(firewall rules, air-gapped servers); the code guard is one layer of that.

### 3.7 Practical tools
- `caffeinate -i <command>`: keeps the Mac awake until that command finishes (closing the lid still sleeps it).
- Monitoring: `ollama ps` (loaded model, must be "100% GPU"), `sudo asitop` (live dashboard),
  `sudo powermetrics --samplers cpu_power,gpu_power,thermal -i 2000` (thermal pressure should be
  "Nominal"), `memory_pressure`.
- **The MacBook Air has no fan:** under long load it throttles, so keep it plugged in and on a hard surface.

---

## Part 4. Choosing the model: bake-off, validation, prompts

### 4.1 Why these 3 candidates
Criteria: (1) open weights with a commercial licence: **both families are Apache 2.0** (Gemma 4 is the
first Gemma under Apache 2.0; earlier Gemma had Google's own terms); (2) fits 16 GB at 4-bit with room
for parallel slots; (3) recent (2026), strong instruction following, native structured output;
(4) multilingual including Mongolian (Qwen 3.5: 201 languages; Gemma 4: 140+); (5) a meaningful design:
**Qwen 3.5 4B vs 9B** = same family, two sizes (does bigger help?); **Gemma 4 E4B** = a different family with
an efficient design (~4B effective parameters per token); (6) available in Ollama.
**Rejected:** Llama (licence, weaker multilingual), Gemma 4 26B and 31B and Mistral Small 24B (too big),
small Phi models (weaker multilingual).

### 4.2 What a "bake-off" is
From cooking contests: everyone makes the same recipe under the same conditions and the same judges
score them. In ML: **a head-to-head comparison on the same test**. Five ingredients, all present:
same data (59 dev conversations), same conditions (same prompt, temperature 0, seed 42, context, hardware),
**criteria fixed before running**, several kinds of criteria (accuracy, JSON reliability, speed, memory,
licence), and uncertainty reported (bootstrap 95% CIs).

### 4.3 The decision rule, written before the run
1. Gates: valid JSON on first pass ≥ 98% **and** estimated full run ≤ 1.5 h.
2. Rank by `(sentiment macro-F1 + topic macro-F1) / 2`.
3. If two models are within 0.02, the faster one wins.
**Why fix it first:** choosing criteria after seeing results lets you justify any winner (the "garden of
forking paths").

### 4.4 Metrics, explained simply
- **F1** combines precision (when you say "frustrated", how often are you right?) and recall (of all
  frustrated customers, how many did you find?).
- **Macro-F1** = F1 per class, averaged with **equal weight**, so rare classes count.
- **Majority-class baseline:** a "lazy model" that always answers *neutral* gets 55% accuracy but a
  macro-F1 of only **0.18** (0.71 on neutral, 0 on the rest). The real model must beat that.
- **Cohen's κ:** agreement corrected for chance (0.21–0.40 fair, 0.41–0.60 moderate, 0.61–0.80 substantial).
- **Bootstrap 95% CI:** resample the data 1,000 times and recompute; the range where the true score
  probably lies.
- **Why sentiment F1 is low:** only 27 positive conversations in 1,000, so about 1–2 in the dev set; one
  mistake there drags macro-F1 down. Plus the labels are GPT-3.5's *intended* sentiment, not human truth.

### 4.5 Bake-off results (dev, n = 59, prompt v1)
| Model | Sentiment F1 (95% CI) | Topic F1 (95% CI) | κ sentiment | s / conv | Full run | Result |
|---|---|---|---|---|---|---|
| qwen3.5:4b | 0.257 (0.18–0.33) | 0.586 (0.44–0.71) | 0.19 | 4.3 | 1.2 h | passes gates, lowest score |
| **gemma4:e4b** | **0.381 (0.27–0.48)** | **0.614 (0.49–0.73)** | 0.29 | **3.7** | **1.0 h** | **winner** |
| qwen3.5:9b | 0.477 (0.37–0.57) | 0.649 (0.51–0.75) | 0.50 | 7.8 | 2.2 h | fails the speed gate |
**Readings:** the rule protected the decision (the 9B is more accurate but breaks the pre-set speed limit);
**trade-off insight:** +0.10 sentiment F1 for 2.1× the time, so **on a bank GPU server the 9B would be
the choice**; the confidence ranges overlap, so the accuracy gap is likely but not certain; topic is easier
than sentiment; JSON was 100% valid for all models; parallel requests gave about 4× throughput.

### 4.6 Model validation in banking (Model Risk Management)
**Two meanings:** in ML, a "validation set" is tuning data; in **banking**, **model validation** is a formal,
documented process proving a model is fit for purpose before use, and checking it during use. It is part
of **Model Risk Management (MRM)**.
**The reference:** US guidance **SR 11-7** (2011), **replaced on 17 April 2026 by SR 26-2** (Fed, FDIC, OCC),
which keeps the core principles at a higher level. Mongolian banks follow the Bank of Mongolia's rules;
these principles are the common international reference.
**Core ideas:**
1. **Conceptual soundness:** is the design sensible and documented? **Outcome analysis:** do outputs match
   reality (vs known answers, baselines, alternatives)? **Ongoing monitoring:** keep checking after deployment.
2. **Effective challenge:** critical review by objective, independent experts, not only the developer.
3. **Proportionality:** rigour matching the risk (credit scoring ≫ an internal analytics tool).
**Our project mapped honestly:**
| Element | Done | Gap |
|---|---|---|
| Purpose and scope | CX insight, not decisions about individual customers | – |
| Data quality | Cleaning log, masking, synthetic-data findings | Real bank data |
| Conceptual soundness | Every choice justified and documented | – |
| Outcome analysis | Macro-F1 and κ on held-out test with CIs | Human gold set |
| Benchmark vs alternatives | 3 models, 2 prompts, same conditions | – |
| Baseline | Majority class | – |
| Robustness | Score weight sensitivity; LLM vs rule cross-checks | Re-run stability test |
| Implementation | Forced JSON, locality guard, test server, resume | – |
| Limitations | Documented | – |
| Ongoing monitoring | Plan | Not built |
| Effective challenge | Blind A/B audit | **An independent validator** |
| Third-party model / licence | Apache 2.0, pinned versions | Vendor documentation |
**Why LLMs are harder to validate:** the prompt is part of the model (version and test it); outputs can vary
(temperature 0, seed, pinned version); the model is third-party (validate the *use*); ground truth is fuzzy
(κ and a human audit); LLM-as-judge bias (anchors, rules, cross-checks).
**One-breath interview version:** "I ran a controlled bake-off with the same data, the same prompt, criteria fixed in advance,
accuracy with confidence intervals, plus speed, reliability and licence. That's essentially the outcome-analysis and
benchmarking part of bank model validation in the SR 11-7 / SR 26-2 sense. Before production, what's missing is
independent validation, a gold set on the bank's own data, and ongoing monitoring."

### 4.7 Prompts v1 vs v2
| | v1: zero-shot with definitions | v2: few-shot |
|---|---|---|
| Content | Role, rules, definitions for every field, 1–5 anchors, rationale before scores | v1 + **2 invented worked examples** (no data leakage) |
| Length | ~460 words | ~760 words |
**Why only 2 variants:** time (about 5 min each) and **overfitting**: trying many prompts on 59 examples mostly
selects luck (multiple comparisons). **Why these 2:** the most common prompt question, "do examples help
beyond clear definitions?" (few-shot: Brown et al., 2020). One variable changes.
**Decision (same rule, on the winning model only):** v1 = (0.381 + 0.614) / 2 = **0.497**; v2 = (0.345 + 0.571) / 2
= **0.458** → **v1 kept**. The difference is within the CIs, so the honest claim is "**no evidence that
examples help**"; keep the simpler, cheaper prompt.
**Likely reason:** examples bias predictions toward their own labels (Zhao et al., 2021, *Calibrate Before
Use*: majority-label and recency bias). Our examples showed *frustrated* and *positive* while the data is 55%
neutral and 2.7% positive. Lesson: examples must be representative.
**Not tested:** full chain-of-thought or thinking mode (3–5× slower), separate prompts per task (2× calls),
self-consistency voting (3× calls). These are listed as next steps.

---

## Part 5. Bugs and incidents, and what each one taught us
1. **Agent-experience ordering (substring trap).** The validity test needs inexperienced (0) < junior (1) <
   experienced (2). The code checked `"experienced" in text`, and "**in**experienced" contains "experienced",
   so inexperienced agents were ranked as the most experienced, with no error message. Caught by printing the
   real label values. Fixed by checking "inexperienced" first. *Lesson: print unique values before mapping
   categories.*
2. **Label matching 995 → 997.** The labels are linked by a fingerprint of the text. The old fingerprint broke
   on single-character differences (most likely special characters changed by Excel). Fix: keep letters and
   digits only, after Unicode normalisation, plus a fallback on the first 300 characters. Tested on
   altered copies. *Lesson: a pipeline must account for every row.*
3. **Card and account counts ("26" → 3 + 7).** Context-based tags mislabelled phone and shop-account numbers
   as bank accounts. Fixed with a stricter rule (customer lines; a bank word and a long number in the same
   line), then **every match was read by hand**. *Lesson: verify headline numbers by reading examples.*
4. **Gemma licence.** It was listed as "Gemma Terms of Use"; Gemma 4 is Apache 2.0. Fixed in the
   script, the deck and the guide. *Lesson: re-check facts that may have changed.*
5. **The full run used the wrong model.** `config.yaml` still said `qwen3.5:4b`, so the 1.5-hour run used the
   model that came last on sentiment. Caught from the log line. Re-running with Gemma; the Qwen output is
   kept as a backup and as a second-model agreement check. *Lesson: check the first log line, and
   make the config match the decision.*

---

## Part 6. Status and next steps
**Done:** data understanding, cleaning, EDA, masking, features, environment, bake-off, prompt ablation,
the deck generator (EN + MN), and these documents.
**Running:** `04_analyze.py` with gemma4:e4b + v1 (about 1–1.5 h).
**Next:**
1. `01b_profile.py` → `05_topics.py` (about 3–5 min) → review `taxonomy_draft.yaml` (10 min) →
   `--accept-draft` or `--classify` (seconds).
2. `06_score.py` → `07_insights.py` (seconds) → `08_evaluate.py` (about 6 min).
3. Blind audit of 50 conversations (20 min) → `08_evaluate.py --score-audit`.
4. Send `outputs/` → final EN and MN decks → visual check → reply-all email by about 14:00.

---

## Part 7. Quick interview answers
- **Why not GPT-4 or Claude?** The brief requires local processing; for a bank this is data residency and
  control, and local cost per conversation is near zero.
- **How do you know the sentiment is right?** Macro-F1 and κ on a held-out test set, a majority baseline,
  bootstrap CIs, and a blind A/B audit for cases where the label may be wrong.
- **Isn't using the original labels cheating?** Used only for model choice (dev) and evaluation (test),
  never as input, and disclosed. At the bank, the equivalent is a small human-labelled gold set.
- **Why remove only 3 rows?** Rule-based and logged; over-cleaning hides real patterns.
- **Why keep stage directions?** They are the only stand-in for waiting time; real platforms log this natively.
- **Why a 4B model and not the more accurate 9B?** The pre-set speed rule on this laptop; on a bank GPU
  server, the 9B.
- **What would you do with the bank's real data?** A Mongolian gold set (~200 chats), multilingual models,
  NER-based masking, register-number masking (already coded), IDs and timestamps logged, drift monitoring,
  an independent validator.

---

## References
- Tukey, J. W. (1977). *Exploratory Data Analysis.*
- Cohen, J. (1960). A coefficient of agreement for nominal scales. — Landis & Koch (1977), interpretation of κ.
- Efron, B. (1979). Bootstrap methods.
- Brown, T. et al. (2020). Language Models are Few-Shot Learners. *NeurIPS.*
- Zhao, Z. et al. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. *ICML.*
- Kwon, W. et al. (2023). Efficient Memory Management for LLM Serving with PagedAttention (vLLM). *SOSP.*
- Zheng, L. et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS.*
- Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\*.*
- Board of Governors of the Federal Reserve System (2011). SR 11-7: Guidance on Model Risk Management;
  superseded by SR 26-2 (April 2026).
- PCI Security Standards Council. Information Supplement: Protecting Telephone-Based Payment Card Data.
- Law of Mongolia on Personal Data Protection (17 Dec 2021, in force 1 May 2022).
- Google (April 2026). Gemma 4 released under Apache 2.0. Qwen Team: Qwen 3.5 (201 languages).
