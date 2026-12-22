# ComicOracle — project journey

A chronological record of how ComicOracle was built, what was decided at each step, what
went wrong, and the measured numbers behind every claim. Written as source material for
the portfolio site and interviews. Every number here comes from a script run whose output
is in the repo (`eval/results/`) or from a recorded live check, never an estimate unless it
says so.

Repo: https://github.com/TADebugs/ComicOracle · Case study: https://comicoracle.tanmaydesai.xyz

---

## Phase 1 — basic RAG (merged as PR #1)

**Goal:** answer questions about a fictional universe with citations, using a real RAG stack.

- **Pivot on day one:** the plan targeted the Marvel Developer API, but its portal was down
  and redirecting. The data source was switched to **PokeAPI** (free, no key), keeping the
  same pipeline design.
- Pipeline: fetch Pokémon + Pokédex species data → chunk (~600 tokens, 100 overlap) → embed
  with OpenAI `text-embedding-3-small` → **ChromaDB** → retrieve top-k → answer with
  citations via LangChain.
- Fix along the way: re-running ingestion appended duplicates, so ingestion now resets the
  collection and rebuilds.

## Phase 2 — production RAG

**Goal:** make retrieval robust and stop the model from guessing.

- **Hybrid retrieval:** BM25 (exact terms like "Electric-type") + vector search (meaning),
  merged with reciprocal rank fusion (`EnsembleRetriever`, 0.5/0.5).
  *Why:* the corpus is short fact sentences, so exact-term matching matters, but questions
  are phrased freely, so semantic search matters too.
- **Cross-encoder reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` narrows 15 candidates
  to the best 5. Small (~90 MB), CPU-fast.
- **Citation enforcement (confidence gate):** if every reranked chunk scores below 0.0, the
  app returns "I don't have enough information to answer that." *without calling the LLM*.
  *Evidence:* relevant queries scored roughly 2 to 8+, out-of-corpus queries roughly −10 to
  −11, so 0.0 sits in the gap. The prompt also tells the model to decline in exactly those words.
- **Versioned prompts** (`prompts/qa_prompt_v1.txt`, `v2`, changelog).
- Streamlit UI with the retriever and reranker cached.

## Phase 3 — observability + evaluation (started July 2026, finished and merged 2026-12-22, PR #3)

### Track A — corpus expansion (July 2026)
Evolution chains, notable moves (attacking moves ranked by power, status moves dropped),
egg groups, habitat, generation, type matchups. Result: **4,200 chunks** (200 Pokémon
profiles + 4,000 Pokédex entries). Full ingestion takes **~62 s**.

### Track B1 — Langfuse tracing (July 2026)
One trace per question with nested steps: `hybrid_retrieval` (which retriever found each
chunk: vector, BM25 or both), `rerank` (scores), `generation` (prompt, tokens). Best-effort
by design: off without keys, and a tracing failure never breaks an answer.

### Picking the project back up (2026-12-22)
The work had sat on an unmerged branch for five months with a written handoff plan for
the remaining tasks (B2–B6).

- **Environment problem:** the local clone lived in `~/Documents`, which syncs to iCloud.
  A git merge failed with `index.lock write error: Operation timed out`. Fix: a fresh clone
  outside iCloud (`~/ComicOracle`), since a virtualenv, model weights and a vector DB don't
  belong in a synced folder anyway.
- **Tooling drift:** a newer `ruff` flagged 5 lint errors that would also fail CI (unpinned
  ruff). Fixed properly: tracing failures are now *logged* instead of silently swallowed,
  and a test asserts the specific `ValidationError` instead of a bare `Exception`.

### B2 — metrics dashboard, verified live
Every request appends latency, tokens, cost, declined and error flags to a JSONL log; the
Streamlit "📊 Metrics" panel summarizes it. Verified on the real app with 6 questions
(including 2 deliberately unanswerable): **p50 1.8 s, p95 3.5 s, ~$0.0001 per answered
question (gpt-4o-mini), citation coverage 66.7%** (the two declines). Unlike tracing, a real
pipeline error is recorded *and re-raised*, so metrics never hide failures.

### B3 — golden dataset
- **Principle:** reference answers are computed from PokeAPI's raw JSON, never by asking
  the system and saving its answers (that would measure agreement with itself).
- Seeded sampling (seed 42), 8 Pokémon per category, plus hand-written Pokédex-text
  questions (each checked against the actual entries) and unanswerable ones, including
  **real Pokémon that were never ingested** (Garchomp, Lucario, Riolu), which the model knows
  from pretraining and must still refuse.

### B4 — RAGAS evaluation
- RAGAS 0.4.4's newer `metrics.collections` API was checked against the installed package
  and smoke-tested live first: an answer with one planted false claim scored faithfulness
  **0.5**, as it should.
- Two layers: deterministic (keyword accuracy with whole-word matching, retrieval hit@5,
  decline accuracy, false-decline rate, latency, cost) and LLM-judged (faithfulness,
  context recall, factual correctness).

**First full run (80 questions)** found problems in the *eval*, not the model:
- Faithfulness 0.984, factual correctness 0.941, keyword accuracy 95.7%.
- Two "misses" were correct answers: the keyword was "sing"/"eat", the answers said
  "singing"/"eating". **The keywords were fixed, not the answers.**
- Context recall 1.000 and hit@5 100% meant the questions were too easy (single facts phrased
  like the corpus), so a **two-Pokémon comparison category** was added → 88 questions.

**Final results, two full runs on the same commit:**

| Metric | Run 1 | Run 2 |
|---|---|---|
| Faithfulness | 0.983 | 0.989 |
| Factual correctness (F1) | 0.921 | 0.936 |
| Context recall | 1.000 | 1.000 |
| Keyword accuracy | 100% | 98.7% |
| Retrieval hit@5 | 100% | 100% |
| Unanswerable declined | 10/10 | 10/10 |
| Answerable wrongly declined | 0/78 | 0/78 |
| p50 / p95 latency | 1.5 / 2.2 s | 1.5 / 2.0 s |
| Generation cost per answer | $0.000116 | $0.000116 |

**Findings:**
- **Refusal works in two layers.** The reranker gate blocked 7 of 10 unanswerable questions
  before any LLM call; the other 3 were about Pikachu (scores 2.1, 4.3, 1.5), passed the
  gate, and were refused by the prompt. Neither layer alone catches all 10. Lucario scored
  −0.4, just under the threshold.
- **No hallucinated facts:** faithfulness 1.000 in every category except type matchups.
- **Judge noise is real:** the same correct answer scored factual correctness 1.0 in one
  run and 0.0 in the other; 8 questions swung by more than 0.2, while the aggregate moved
  only ~1.5 points. So the CI gate checks aggregates, never single questions.

### B5 — CI quality gate
- `eval.yml` runs the full eval on PRs touching `src/`, `prompts/` or `eval/` and fails the
  build if any metric drops below `eval/gate.json`. A missing metric also fails.
- **Floors** sit a few points under the lower of the two runs: faithfulness 0.95, context
  recall 0.95, factual correctness 0.85, keyword accuracy 0.93, hit@5 0.95, decline accuracy
  0.90. All real runs pass; a synthetic degraded run fails with one message per metric.
- **Design decision:** the plan suggested a small eval-only corpus for cheap CI. Measured,
  full ingestion is ~60 s, and a small corpus would make retrieval artificially easy, so CI
  builds the **real** index and caches it keyed on the ingestion code.
- **Mistake caught by the gate's own logs:** the first CI run failed with a 401. The
  repo secret had been saved as `OPENAI_API_KEY=sk-...` (the whole `.env` line) instead of
  just the key; GitHub's masked log showed the value starting with `OPENAI_A…`. Re-set by
  piping only the value from `.env`.
- **First passing CI eval** (fresh GitHub machine, 14m29s): faithfulness 0.968, factual
  correctness 0.945, keyword accuracy 97.4%, hit@5 100%, 10/10 declines, p50/p95 2.9/3.8 s
  (shared CI machines run the reranker slower than a laptop).

### Langfuse, verified live (2026-12-22)
- A real question produced a trace with all four nested steps, per-chunk retriever labels,
  rerank scores, the exact prompt and token usage.
- **Bug found:** Langfuse's setup screen now issues `LANGFUSE_BASE_URL`; the app only read
  `LANGFUSE_HOST`. It worked by coincidence (default URL); a US-region URL would have been
  silently ignored. Now both names work (tested).
- Tagging the generation step with the model lets Langfuse price it: **$0.000084** for 500
  input + 15 output tokens, **exactly matching** the app's own cost calculation, an
  independent check of the cost metric.

### B6 — docs, merge
README results table, architecture diagram with the observability and eval layers,
`docs/phase3-decisions.md`. **PR #3 merged 2026-12-22** with both CI checks green (tests and
the real eval gate). 154 tests.

---

## v2 — retrieval ablation + agentic RAG (in progress, branch `v2-agentic-rag`)

**Why:** coming back to a finished project to make it measurably better, and to answer two
questions with data:

1. *What does each retrieval piece actually buy?* Remove them one at a time (vector-only,
   BM25-only, hybrid without rerank, hybrid + rerank) and measure.
2. *What can an agent do that a fixed pipeline can't?* Give gpt-4o-mini two tools,
   `search_pokedex` (the existing retrieval) and `query_stats` (filter/sort over structured
   PokeAPI data), and measure what changes.

**Plan** (design: `docs/superpowers/specs/2026-12-22-v2-agentic-rag-design.md`):
- A **hard question set** first, because the current 88 questions already score 100% on
  retrieval, so neither experiment would show anything on them: filter ("Which Gen I
  Fire-types have Speed above 90?"), "highest/lowest", multi-step ("Which Pokémon in
  Bulbasaur's line is heaviest?"), reworded ("What's Pikachu's kryptonite?"), unanswerable.
- Ablation table on both sets.
- Agent with fixed-schema tools (no model-written SQL), same refusal guarantee, Langfuse
  span per tool call.
- Classic vs agent on both sets, an agent CI gate on the hard set, and a no-regression gate
  on the 88.

*Results will be added here as runs complete.*
