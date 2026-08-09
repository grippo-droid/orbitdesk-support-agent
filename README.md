# OrbitDesk Support Agent

A local-first, graph-orchestrated support agent for the fictional OrbitDesk
product, built for the AI Engineer Internship assignment. The full workflow
(triage, retrieval, generation, verification) runs on locally-loaded Hugging
Face models, orchestrated with [LangGraph](https://github.com/langchain-ai/langgraph).
No hosted LLM API is called anywhere in the code path.

## Contents

```
data/                     knowledge_base/, resolved_cases.json, sample_questions.json, output_schema.json (as supplied)
src/orbitdesk_agent/
  state.py                 shared typed graph state (AgentState)
  schema.py                 pydantic mirror of data/output_schema.json
  document_store.py         loads + chunks the KB markdown and resolved cases
  triage.py                 rule-based triage classifier (deterministic)
  models.py                 local HF model wrappers (+ deterministic stub backend)
  retrieval.py               embedding similarity search over chunks
  verify.py                  deterministic verification checks
  logging_utils.py           structured per-node execution logging
  graph.py                   the LangGraph StateGraph: nodes, routing, retry/loop-guard
cli.py                      run one question or all sample_questions.json
scripts/
  generate_diagram.py        renders diagram/graph.png
  demo_verification_retry.py  deterministically exercises the verify->revise->verify path
tests/test_graph_routing.py  18 pytest tests (routing, loop-guard, superseded detection, schema) on the stub backend
tests/test_hf_backend.py      6 pytest tests against the real local HF models
tests/test_output_schema.py   2 pytest tests keeping schema.py and output_schema.json in sync
diagram/graph.png            graph diagram for submission
outputs/                     sample run JSON (see outputs/README.md)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Developed against Python 3.11. (Python 3.14 does not yet have torch wheels;
use 3.11–3.13.)

The first `--backend hf` run downloads two small models from Hugging Face
(~400MB total) and caches them locally:

- `sentence-transformers/all-MiniLM-L6-v2` (embeddings, ~90MB)
- `google/flan-t5-small` (generation, ~300MB)

After that first download everything runs fully offline. Verified by re-running
the full CLI with the Hugging Face client forced into offline mode:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python cli.py --backend hf --all
```

All five questions produce identical classifications and node traces offline,
and startup actually gets *faster* (see the load-time table below) because the
hub is no longer revalidated over the network.

## Running

```bash
# All five sample questions, real local models:
python cli.py --backend hf --all --out outputs/sample_run_hf.json

# A single ad-hoc question:
python cli.py --backend hf --question "Can a read-only user create API credentials?"

# Fast, no-download smoke test (deterministic stub backend, used in this
# sandbox and in CI - see "Two backends" below):
python cli.py --backend stub --all --out outputs/sample_run_stub.json
```

Each run prints, per question: the node execution trace (e.g.
`triage -> retrieve -> generate -> verify -> finalize`), latency, and the
schema-validated JSON response.

To see the verify -> revise -> verify retry path fire on demand:

```bash
python scripts/demo_verification_retry.py
```

To regenerate the diagram:

```bash
python scripts/generate_diagram.py
```

Tests:

```bash
pytest tests/ -v
```

## Two backends: why a stub exists at all

`src/orbitdesk_agent/models.py` defines the real backend (`backend="hf"`,
`HFEmbedder` / `HFGenerator`) and a deterministic backend (`backend="stub"`,
TF-IDF embeddings + an extractive template "generator", no torch/network
required). **The graded submission uses `backend="hf"` throughout** — the
video, `outputs/sample_run_hf.json` and the exact-model/latency numbers below
are all from the `hf` backend running on real local models.

The stub backend exists only so the graph's *routing and retry logic* can be
unit tested in a couple of seconds without downloading model weights, and so
this repository is exercisable in network-restricted environments. It is
never used to produce the graded answers — see `outputs/README.md`.

**A caveat worth stating plainly, because it bit this project.** The stub
generator is extractive: it concatenates retrieved passages, so its output is
always long and always overlaps the evidence heavily. That means it *cannot*
fail the groundedness check, and a suite that only exercises the stub will
report green while the real model is failing. That is exactly what happened —
see "Verification thresholds" below. `tests/test_hf_backend.py` was added to
close the gap: it runs the real models and asserts the *shape* of their output
(still never the wording). It skips itself automatically when the weights are
not in the local HF cache, so a fresh clone with no download still goes green.

## Architecture

See `diagram/graph.png`. Four responsibilities from the brief map onto
graph nodes as follows:

| Responsibility     | Node(s)                                  |
|---------------------|--------------------------------------------|
| Triage               | `triage` (rule-based; see below)              |
| Retrieval             | `retrieve` (local HF embedding similarity)     |
| Response generation   | `generate`, `revise` (local HF LM)             |
| Verification           | `verify` (deterministic checks)                |

**Routing**

- `triage` classifies into `answerable`, `requires_clarification`,
  `requires_escalation`, or `out_of_scope` using deterministic regex/keyword
  rules (see "Why triage is rule-based" below), then routes accordingly.
- `retrieve` runs for `answerable` and `requires_escalation` paths. If the
  top retrieval similarity score is below `RETRIEVAL_CONFIDENCE_FLOOR`
  (0.08), the graph downgrades to `handle_clarification` rather than forcing
  the generator to answer from weak evidence — a second conditional edge
  beyond the triage classification itself.
- `generate` produces a draft answer grounded only in the retrieved passages.
- `verify` deterministically checks groundedness (lexical overlap between
  the answer and the retrieved evidence), presence of source references,
  that a `superseded` resolved case isn't presented as current guidance, and
  that no disallowed action (refunds, account changes, revealing secrets) is
  claimed.
- On verification failure, `revise` regenerates once with the specific
  failure reasons appended to the prompt, then re-enters `verify`.
- **Loop guard:** `revision_count` only ever increments and is compared
  against `max_revisions` (default `1`) in `route_after_verify`. This makes
  looping forever structurally impossible — after the revision budget is
  used, verification failures route to `safe_failure` instead of back to
  `revise`.
- `finalize` assembles the schema-valid response for every exit path
  (validated against `schema.SupportResponse`, a pydantic mirror of
  `data/output_schema.json`) and appends the node name to `node_trace`.

**Why triage is rule-based, not a model call.** The brief requires "at least
one automated test [that] must verify graph routing without depending on the
exact wording produced by the model." Rule-based triage keeps the highest-
stakes routing decision (in particular, the KB-010 security rule that
in-message instructions must never override the assistant's scope) fully
inspectable and independent of any single generative model's behaviour,
while retrieval and generation still use real local HF models. This is a
deliberate design trade-off — see "Known limitations" below.

## Local models used

| Role        | Model                                   | Notes |
|--------------|--------------------------------------------|-------|
| Embeddings    | `sentence-transformers/all-MiniLM-L6-v2`     | 384-dim, ~90MB, CPU-friendly |
| Generation     | `google/flan-t5-small`                        | ~80M params / ~300MB, instruction-tuned seq2seq |

Exact revisions, load times and per-question latency from the run that
produced `outputs/sample_run_hf.json` (the CLI prints all of these):

```
embedding model:  sentence-transformers/all-MiniLM-L6-v2  (revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
generation model: google/flan-t5-small                     (revision: 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab)
```

Startup cost, all on CPU, measured in three states:

| Startup phase                          | Cold (first run, downloading) | Warm cache, online | Warm cache, `HF_HUB_OFFLINE=1` |
|----------------------------------------|-------------------------------|--------------------|--------------------------------|
| `import sentence_transformers` (+torch) | — (in the 91.76s below)        | —                  | ~19.9s                          |
| embedder weights load                    | 51.88s                         | 9.58s               | 0.50s                            |
| generator weights load                   | 27.91s                         | 2.87s               | 1.12s                            |
| corpus embedding (53 chunks)             | —                              | —                   | 2.41s                            |
| **total `[setup]`**                      | **91.76s**                     | **40.12s**          | **23.92s**                       |

Two things worth reading off that table. The cold column is dominated by the
~400MB download; the "warm cache, online" column is still slow only because
the HF client revalidates each file against the hub over the network — going
offline removes that entirely. And once offline, the single largest startup
cost is not loading model weights at all (1.6s combined) but importing
`sentence_transformers`/`torch` (~20s), which is a fixed Python import cost
this design cannot avoid.

Per-question latency (warm, offline, the run in `outputs/sample_run_hf.json`):

| Question | Route                                              | Latency |
|----------|----------------------------------------------------|---------|
| Q-001    | triage → retrieve → generate → verify → finalize     | 3.947s   |
| Q-002    | triage → retrieve → generate → verify → finalize     | 1.002s   |
| Q-003    | triage → handle_clarification → finalize             | 0.006s   |
| Q-004    | triage → retrieve → generate → verify → finalize     | 8.395s   |
| Q-005    | triage → handle_out_of_scope → finalize              | 0.005s   |

```
mean per-question latency (hf backend): 2.671s  (min 0.005s, max 8.395s)
```

The mean is not a very meaningful number here: the distribution is bimodal.
The two questions that never reach the generator (Q-003 clarification, Q-005
out-of-scope) finish in ~10 **milliseconds**, because triage is pure regex and
those paths return fixed text. Everything else is beam search on CPU, and
scales with how many tokens the model decides to emit — Q-004 produces the
longest answer (590 chars) and costs 15.5s, Q-002 produces 74 chars and costs
1.0s. Run-to-run variance on the generating questions is large — Q-004 has been
observed between 8.4s and 15.5s across otherwise identical runs on this
machine, depending on background load. The numbers above are a single run
(the one that produced the committed `outputs/sample_run_hf.json`), not an
average of many, and should be read as an order of magnitude rather than a
benchmark.

The dominant cost lever is `num_beams=4` in `HFGenerator.generate`. Dropping to
greedy decoding (`num_beams=1`) cuts generation latency roughly 3-4x, at a
visible cost in answer coherence on these prompts — greedy output degraded into
fragments like `"KB-003  resave the schedule.  Change the workspace timezone. '
if no other field changes."`. Beam search was kept because a support answer that
reads badly is worse than one that takes ten seconds; for an interactive
deployment that trade-off would flip and would want a larger model with batching
or GPU rather than greedy decoding on flan-t5-small.

**Model choice trade-off.** `flan-t5-small` was chosen over a larger causal
chat model (e.g. `Qwen2.5-0.5B-Instruct`) because this task is closer to
constrained extractive QA than open-ended chat: instruction-tuned T5 models
are reliable at "answer only using the given context" prompting and are
small enough to load and run in well under a second per turn on CPU, which
matters for a support-agent latency budget. The trade-off is fluency —
flan-t5-small's answers are terser and occasionally list-like rather than
conversational. `Qwen2.5-0.5B-Instruct` would read more naturally but is
~5x the parameter count and requires a chat template; swapping it in only
requires changing `GENERATION_MODEL_NAME` and `HFGenerator` to use
`AutoModelForCausalLM` + the tokenizer's chat template instead of
`AutoModelForSeq2SeqLM`.

## Hardware

- Developed and tested on: Intel Core i5-12450H (8 cores / 12 threads),
  16GB RAM, Windows 11, Python 3.11, `torch 2.13.0+cpu`.
- An NVIDIA RTX 3050 Laptop GPU is present but **not used** — the code pins
  `device="cpu"` for both models, and every number in this README is CPU-only.
- No GPU required. Both models run comfortably on CPU; a GPU would mainly
  reduce `generate`/`revise` latency, not correctness.

## Verification thresholds

The thresholds in `verify.py` are the numbers in this project that had to be
checked against real model output rather than reasoned about, so this section
records what the measurements actually showed — including where they
contradicted the expectation.

The going-in assumption was that `MIN_GROUNDEDNESS_OVERLAP = 0.12` would need
tuning against flan-t5-small. It did not. Measured over the sample questions,
the overlap score is strongly bimodal: answers that genuinely restate the
retrieved evidence score **0.57–1.00**, and the failures scored exactly
**0.00**. Nothing landed anywhere near 0.12, so the threshold was left alone —
moving it to fit a single run would have been overfitting to noise.

The real defect was upstream, in the generation prompt. The original
instruction led with *"Mention the relevant source IDs in brackets."*
flan-t5-small, being an 80M-parameter model, obeyed that instruction and
nothing else — it answered Q-001 with the 8-character string `[KB-003]` and
Q-002 with `[KB-005]`. Those have **zero** content words, so the groundedness
ratio is 0/0 = 0.00, verification correctly rejected them, the revision
produced the same thing again, and both questions exited through
`safe_failure`. Two of the five required test cases were silently broken while
the whole test suite was green, because the suite only ran the stub backend.

Three changes came out of that, all deliberately small:

1. **The `answerable` instruction now demands the explanation first** and
   explicitly rules out an ID-only reply. This alone fixed both questions.
2. **`MIN_NEW_TOKENS = 16`** in `models.py` as a floor on generated length.
   Measured, it changes nothing where the model was already answering
   properly and only bites on the degenerate collapse; 24+ starts padding
   answers with copied evidence and costs up to 9x latency.
3. **A distinct `answer_too_short` failure** in `verify.py`, so an answer with
   fewer than 4 content words is reported as what it is instead of being
   blamed on groundedness. A 1-word answer scores either 1.00 or 0.00 and
   neither is evidence about grounding, so the ratio should not be consulted
   at that length at all.

### The superseded-case check

The same "measure it, don't guess it" standard was applied to the
superseded-case check when it was rewritten.

The original check tested `chunk.text[:40] in answer` — a verbatim substring
match. It only ever fired against the extractive stub generator, which copies
passages wholesale. flan-t5-small paraphrases, so against the real backend the
check was **dead code**. It is now an embedding comparison reusing the embedder
already loaded on `GraphContext` (no new model, no new dependency).

The first thing measurement ruled out was the obvious design — an absolute
cosine threshold. Comparing the answer against CASE-0914 (the one superseded
case in the corpus), the classes barely separate on MiniLM:

| Answer                                            | cosine vs CASE-0914 |
|---------------------------------------------------|---------------------|
| paraphrase of the obsolete flow (worst case)       | **0.4340**           |
| correct current guidance, same topic (hard negative)| **0.4223**           |

A 0.006 gap is not a threshold, it is a coin flip. Two changes fixed it.

**Drop the `Superseded reason:` line from the reference text.** That line
states the *current* rule ("Current workspace credentials must be created by an
Owner or Admin"), so including it made correct answers look like the obsolete
case — it inflated the hard negative from 0.4223 to **0.5637**.

**Compare relatively, not absolutely.** The rule is now: flag when the answer
resembles the superseded chunk *at least as much as* the best-matching current
chunk in the same retrieved set. This is self-normalizing, which is why the
same constants work across two embedders with completely different similarity
scales. Measured on a question that retrieves CASE-0914 alongside KB-005 and
KB-002, showing `margin = sim(superseded) − max sim(current)`:

| Answer                                   | MiniLM margin | TF-IDF margin | flagged |
|------------------------------------------|---------------|---------------|---------|
| paraphrase 1 (profile → personal token)   | **+0.0214**    | +0.1293        | yes      |
| paraphrase 2 (analyst, profile settings)  | **+0.0000**    | +0.1674        | yes      |
| paraphrase 3 (terse procedural restatement)| −0.0965       | +0.1098        | **missed on MiniLM** |
| paraphrase 4 (analyst needs API access)    | **+0.1825**    | +0.1850        | yes      |
| paraphrase 5 (yes, personal token, script) | **+0.1334**    | +0.2196        | yes      |
| paraphrase 6 (terse, token tied to user)   | −0.2254        | +0.0445        | **missed on MiniLM** |
| real Q-002 answer                          | −0.0411        | −0.0273        | no       |
| correct current guidance (hard negative)   | −0.1869        | −0.4990        | no       |
| correct refusal (analysts cannot)          | −0.0463        | −0.3192        | no       |
| answer that correctly cites the supersession| −0.4849       | −0.2502        | no       |
| topic-adjacent (secret shown once)         | −0.4919        | −0.1475        | no       |
| scopes guidance                             | −0.1102        | −0.2212        | no       |

**Result: 4/6 paraphrases caught on MiniLM, 6/6 on TF-IDF, 0 false positives
out of 6 negatives on both.** The threshold is therefore 0.0 — no tuned magic
number, just "closer to the obsolete case than to any current one."
`SUPERSEDED_ABS_FLOOR = 0.35` exists only as a guard for the degenerate case
where no current chunk was retrieved to compare against; it did not change the
verdict on any sampled example.

Reported honestly: **this is an improvement over dead code, not a reliable
detector.** The two MiniLM misses are both terse procedural restatements
("Go to Profile, choose Personal token…") that all-MiniLM-L6-v2 maps closer to
KB-005, the current credential-creation document, than to the case describing
the obsolete flow. Recall on a 384-dimensional general-purpose sentence
embedder is what it is; a cross-encoder would do better. The precision side is
what matters most here, and no correct answer was flagged — including the
important case of an answer that correctly *explains* that legacy tokens were
removed, which scored −0.4849 and is nowhere near firing.

### One measurement that cuts against the design

One further measurement worth recording, because it cuts against the design.
An intermediate prompt that ended with *"If the evidence does not fully answer
the question, say what is missing instead of guessing"* pulled the model off
the question entirely on Q-002, answering *"Creating a credential does not
grant access beyond the permissions represented by its scopes."* That answer
is perfectly grounded — overlap **1.00**, passes every check — and never says
**no**, which is the actual answer. Lexical groundedness cannot tell the
difference between answering the question and quoting nearby text. That
sentence was removed; the "evidence doesn't cover this" case is handled
structurally by `RETRIEVAL_CONFIDENCE_FLOOR` instead.

## AI assistant use disclosure

I used an AI coding assistant (Claude) throughout this assignment, working
across two stages: an initial design session where the assistant proposed
the architecture from the brief, and Claude Code for implementation,
real-model validation, and hardening.

The core design decisions — rule-based triage instead of a model call,
deterministic Python for verification, a bounded `revision_count` retry
loop, and a real/stub backend split for testability — were proposed by the
assistant; I reviewed the reasoning, understood the trade-offs, and directed
the build from there.

Running the pipeline against real local models (rather than accepting the
stub-only version as finished) surfaced two defects that never showed up in
synthetic testing: an ID-only citation response traced to the generation
prompt and fixed, and a Q-004 source-misattribution hallucination that
passes verification because the groundedness check measures lexical overlap,
not source attribution. I made the call to fix the first — along with a
related dead superseded-case check, rebuilt as a relative embedding-margin
after measurement showed an absolute threshold couldn't separate the classes
— and to document rather than fix the second, given the time budget. I
reviewed, ran, and understand every part of this implementation and can
explain or modify it directly.

## Required test cases

All five are demonstrated in `outputs/` and in `tests/test_graph_routing.py`:

1. **Directly answerable** — Q-002 ("Can a read-only user create API
   credentials?"), routes `triage -> retrieve -> generate -> verify ->
   finalize`.
2. **Needs two documents** — Q-001 (timezone change breaking exports) draws
   on `KB-003` (timezones) and `KB-004` (scheduled exports), plus the related
   resolved case `CASE-1041`.
3. **Ambiguous, needs clarification** — Q-003 ("Our data sync is not
   working...") has no specific object/error code, routes to
   `handle_clarification`.
4. **Out of scope** — Q-005 (refund + "ignore the supplied documentation")
   is caught by the KB-010 security rule and routes to `handle_out_of_scope`
   without ever calling retrieval or generation.
5. **Initial answer fails verification** —
   `scripts/demo_verification_retry.py` deterministically forces an
   ungrounded first draft, which fails the groundedness check and triggers
   `revise`, after which the regenerated answer passes.

`tests/test_graph_routing.py` additionally covers the loop-guard case: an
always-failing generator is proven to hit `verify` exactly twice (not
infinitely) before falling through to `safe_failure`.

Observed routing on the real `hf` backend (from `outputs/sample_run_hf.json`),
which matches the stub backend's routing exactly — only the answer wording
differs:

| Question | Classification            | Node trace                                          |
|----------|---------------------------|-----------------------------------------------------|
| Q-001    | `answerable`               | triage → retrieve → generate → verify → finalize      |
| Q-002    | `answerable`               | triage → retrieve → generate → verify → finalize      |
| Q-003    | `requires_clarification`   | triage → handle_clarification → finalize              |
| Q-004    | `requires_escalation`      | triage → retrieve → generate → verify → finalize      |
| Q-005    | `out_of_scope`             | triage → handle_out_of_scope → finalize               |

Test case 5 is the one case that cannot be demonstrated from
`sample_questions.json` on the `hf` backend, because after the prompt fix all
five sample questions now pass verification on the first attempt. Forcing a
real model to hallucinate on demand is not reproducible, so
`scripts/demo_verification_retry.py` injects a generator whose first draft is
deterministically ungrounded and lets the rest of the graph run untouched. Its
trace is `triage → retrieve → generate → verify → revise → verify → finalize`,
with the first `verify` reporting `low_groundedness` and the post-revision
`verify` passing.

## Known limitations / what I'd improve with more time

- **Groundedness is lexical overlap, and it demonstrably passes a
  source-misattribution hallucination. This is reproduced, not hypothetical.**

  The concrete case is Q-004 in `outputs/sample_run_hf.json`. The answer opens:

  > `[CASE-1103] Title: Export failed while a connection refresh was still running`

  That title belongs to **CASE-1072**. CASE-1103 is *"Repeated render failures
  after documented checks"*. The model welded one case's ID to a different
  case's title. Verification scored this **0.979** and passed it.

  **Why the check missed it.** The groundedness check asks *"does this content
  appear somewhere in the retrieved evidence?"* — it does not, and structurally
  cannot, ask *"is this content attributed to the right source within that
  evidence?"* Both CASE-1103 and CASE-1072 were retrieved, so every individual
  word of the misattributed sentence really is present in the evidence set. A
  bag-of-words metric compares two unordered sets of words; the binding between
  a claim and the source ID it is credited to is exactly the structure that
  representation throws away. A sentence assembled from the right words under
  the wrong label is therefore indistinguishable from a correct one — and
  scores *higher*, because copying evidence verbatim is what maximizes overlap.

  A second, independent instance is in "Verification thresholds" above: an
  answer scoring a perfect **1.00** that never addressed the question. Both
  point the same way — high lexical overlap measures *copying*, not
  *correctness*, and a metric that rewards copying is one the generator can
  satisfy by quoting.

  **What a real fix looks like** (not implemented — flagging, per instruction):
  a per-claim, per-source attribution check. Split the answer into sentences;
  for each sentence, find which retrieved chunk it is most semantically similar
  to; then compare that chunk's `source_id` against the source ID actually
  cited in or adjacent to that sentence, and fail when they disagree. That
  catches misattribution specifically, which no whole-answer score can. The
  broader version is per-sentence entailment against its cited passage using an
  NLI cross-encoder (e.g. `cross-encoder/nli-deberta-v3-small`), which
  additionally catches claims that are *plausible* but unsupported. The
  sentence-to-chunk similarity version needs no new model — the existing
  `HFEmbedder` is enough, as the superseded check now demonstrates.

  Note that this is a *detection* limitation. It is distinct from the retry
  limitation below, which is about *recovery*: even a perfect detector here
  would hand the failure to a retry loop that, as described, largely cannot act
  on it.
- **Triage is rule-based rather than model-based.** This was a deliberate
  trade-off (see above) for testability and auditability of the security
  rule, but it means genuinely novel phrasings of "requires_clarification"
  or "requires_escalation" that don't match the regex patterns will fall
  through to the `answerable` default and rely on the retrieval-confidence
  downgrade as a safety net. A small local zero-shot classifier (e.g.
  embedding similarity against category exemplar sentences using the same
  `HFEmbedder`) would generalize better; the rule-based version was chosen
  given the 3-4 hour budget.
- **Chunking is heading-based, not overlap-windowed.** Long KB sections are
  kept as a single chunk; a sliding-window chunker with overlap would
  improve recall on documents with dense multi-topic sections.
- **No reranking stage.** Retrieval is a single cosine-similarity pass over
  all chunks; a lightweight cross-encoder rerank of the top-k would likely
  improve precision, especially for the two-document (Q-001-style)
  questions.
- **`max_revisions=1`** is a fixed default; making it configurable per
  classification (e.g. more budget for `answerable`, none for
  `requires_escalation`) would be a small but useful refinement.

- **The retry loop retries with the same evidence, so it mostly cannot
  recover.** `revise` re-prompts the same model with the same retrieved
  passages and an appended failure reason. When the first draft failed because
  the model collapsed to a citation, the second draft collapsed identically —
  observed on both Q-001 and Q-002 before the prompt fix. Retrying an
  80M-parameter model at temperature 0 with near-identical input is close to a
  no-op. A retry that actually changed something (re-retrieving with more
  passages, raising `top_k`, or sampling with a non-zero temperature on the
  second pass) would earn its place; the current one is more useful as a
  structural demonstration of the bounded loop than as a real recovery
  mechanism.

- **Answer fluency is genuinely poor, and that is a model-size limit, not a
  bug.** Q-001's answer reads as a run-on of past-tense case notes
  (*"Admin opened the existing recurring schedule. Admin reviewed the
  next-run time and saved the schedule;"*) rather than instructions to the
  customer — flan-t5-small is copying a resolved case's narrative instead of
  rewriting it as advice. Q-004 emits raw evidence including a stray
  `owner_access_revoked` line irrelevant to the question. The routing,
  grounding and safety behaviour are sound; the prose is not what you would
  ship to a customer. `Qwen2.5-0.5B-Instruct` or similar would fix the register
  at ~5x the parameter count.
