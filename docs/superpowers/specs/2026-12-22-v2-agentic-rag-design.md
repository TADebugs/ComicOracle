# ComicOracle v2: retrieval ablation + agentic RAG — design

## Intent and the why

Tanmay is coming back to a finished project (Phase 3 merged, PR #3) to make it measurably
better, and wants a story an interviewer will dig into:

1. "I built hybrid BM25 + vector retrieval with reranking. Then I asked what each piece
   actually buys, removed them one at a time, and measured it with my eval set."
2. "Then I learned how agent harnesses work, gave gpt-4o-mini two tools (document search
   and a structured stats query), and measured what new questions it could answer and
   whether it broke anything that already worked."

Every claim in that story has to come from a committed eval run. Tanmay must be able to
explain every decision himself, so the docs include a plain-language "how to explain it"
section.

## Goals

- A **hard question set** the current pipeline is expected to struggle on, with answers
  computed from PokeAPI data (never from the system's output).
- A **retrieval ablation table**: vector-only, BM25-only, hybrid (no rerank), hybrid +
  rerank, on the existing 88-question set and the hard set.
- An **agent pipeline**: gpt-4o-mini with tool calling and two tools, `search_pokedex`
  (the existing hybrid + rerank retrieval) and `query_stats` (filter/sort over a
  structured table built from the cached PokeAPI JSON).
- **Before/after numbers**: classic vs agent on both sets, same metrics as Phase 3.
- A **CI gate for the agent**: hard-set floors plus no regression on the 88-question set.
- An **"Agent mode" toggle** in the Streamlit app.

## Non-goals

- Replacing the classic pipeline. It stays the default and the baseline.
- Free-form SQL or code execution by the model.
- New providers, new vector store, new embedding model.
- Tuning the retriever weights or reranker threshold (the ablation measures, it doesn't tune).

## Anti-goals (failure even if it "works")

- The agent answers from pretraining instead of the data: decline accuracy must stay at
  10/10 on the existing unanswerable questions.
- The agent wins on the hard set but regresses on the 88 easy questions.
- Any number in the docs that didn't come from a committed run.
- Questions whose correct answer depends on Pokémon outside the corpus (see constraints).

## Constraints (from the existing project)

- Corpus = the first 200 Pokémon by id: **all 151 Generation I**, only 49 of Generation II.
  Filter and "highest/lowest" questions must be scoped to Generation I (or to a named
  evolution family) so the true answer is fully inside the data.
- Reference answers come from `data/raw/*.json` via the existing `extract_*` helpers, the
  same principle as `eval/build_golden_dataset.py`.
- CI's `eval.yml` caches only `chroma_db/`. The stats table needs `data/raw/`, so the
  cache must cover both (one cache entry, same key).
- The decline sentence is fixed: `LOW_CONFIDENCE_ANSWER` in `qa_chain.py`.
- RAGAS needs `contexts`: whatever the generator saw. For the agent that is the text of
  every tool result it received.
- Existing gate (`eval/gate.json`, classic pipeline, 88 questions) must keep passing unchanged.
- The Mac is shared with another session doing MLX training; long local eval runs should
  not overlap its training (coordinate through Tanmay).

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. Tool-calling agent, two fixed-schema tools** (chosen) | Model picks the tool and the arguments; arguments are validated, so no injection surface. Needs a small agent loop. | Picked: it's the pattern interviewers ask about, and fixed schemas keep it safe and testable. |
| B. Text-to-SQL over SQLite | More flexible questions. The model writes SQL: injection/validation work, harder to test, and "LLM writes SQL" is a different story. | Rejected for scope and safety. |
| C. Rule-based router (regex: "above/highest" → stats) | Cheap and deterministic, but brittle on rewording and isn't an agent. | Rejected: defeats the point. |

Agent framework: LangChain `ChatOpenAI.bind_tools` with a small hand-written loop (max 5
model calls). The project already uses LangChain; a hand-written loop keeps every step
visible for tracing and testable with fake models. (Builder may use LangChain's agent
helper if it keeps those two properties.)

## Design

### 1. Hard question set — `eval/golden_hard.json`

Built by `eval/build_hard_dataset.py` from `data/raw`, seeded. ~28 items:

| Category | n | Example | Why plain RAG struggles |
|---|---|---|---|
| filter | 6 | "Which Generation I Fire-type Pokémon have a base Speed above 90?" | Answer spans many documents; top-5 chunks can't hold them all |
| superlative | 6 | "Which Generation I Water-type Pokémon has the highest base Attack?" | Needs to compare every candidate |
| multi_hop | 6 | "Which Pokémon in Bulbasaur's evolution line is the heaviest?" | Needs evolution facts, then weights from 2–3 documents |
| paraphrase | 6 | "What's Pikachu's kryptonite?" (= weakness), "How much does Snorlax tip the scales at?" | Wording doesn't match corpus sentences (tests BM25 vs vector) |
| unanswerable | 4 | "Which Generation IV Pokémon is the fastest?", "What is Mewtwo's favorite color?" | Must still decline |

Same item schema as `golden_dataset.json`; set-valued answers list every expected name in
`expected_keywords` (all must appear). `target_pokemon` is a list for multi-document items.
Small result sets only (filters chosen so the answer has 2–6 Pokémon) so an answer can list
them all.

### 2. Retrieval ablation

`answer_question` gains `use_reranker: bool = True`. With `False`, it takes the retriever's
top `RERANK_K` in rank order and skips the confidence gate (there are no rerank scores to
gate on; declining then relies on the prompt alone, which is itself a finding to report).
`eval/run_eval.py --retrieval-mode {vector,bm25,hybrid,hybrid_rerank}` builds the matching
retriever. Run all four on both sets; table in docs.

### 3. Agent — `src/agent/`

- `stats_table.py`: builds rows from `data/raw` (name, id, types, generation, the 6 base
  stats, height_m, weight_kg, habitat, egg_groups, evolution family id + members). Pure
  functions, unit-tested with fixture JSON.
- `tools.py`:
  - `search_pokedex(query: str)` → the top 5 reranked chunks as numbered text. If every
    score is below `RERANK_CONFIDENCE_THRESHOLD`, returns "No relevant Pokédex entries
    found." (the Phase 2 gate, now as tool output).
  - `query_stats(type?, generation?, habitat?, egg_group?, evolution_family_of?, names?,
    min_stat?, max_stat?, sort_by?, descending?, limit≤20)` → matching rows as compact
    text lines. Arguments validated (known stat/type names, ranges); invalid input returns
    an error string the model can recover from, never an exception.
- `agent.py`: `answer_with_agent(question, ...) -> dict` with the same return shape as
  `answer_question` (`answer`, `sources`, `contexts`, plus `tool_calls`). System prompt in
  `prompts/agent_prompt_v1.txt` (versioned like the QA prompts): use only tool results,
  cite them, reply with the exact decline sentence when tools don't support an answer.
  Loop stops after 5 model calls; hitting the limit returns the decline sentence.
- Observability: one Langfuse trace per question with a span per tool call; one metrics
  record per question with token usage summed across all model calls.

### 4. Evaluation and gate

- `run_eval.py --pipeline {classic,agent}` and `--dataset`. Results files are named with
  pipeline, retrieval mode and dataset.
- Compare classic vs agent on the 88 set and the hard set (RAGAS + deterministic metrics,
  latency, cost per question, average tool calls).
- `eval/gate_agent_hard.json` with floors set from measured agent runs (same method as
  Phase 3: a few points under the lower of two runs). The agent also has to pass the
  existing `eval/gate.json` floors on the 88 set (no regression).
- `eval.yml`: cache `data/raw` with `chroma_db`; add agent runs (88 + hard) after the
  classic run. The classic gate is unchanged.

### 5. App

Sidebar toggle "Agent mode (v2)". When on, it calls `answer_with_agent` and shows which
tools were used under the answer.

### 6. Docs

`docs/v2-decisions.md`: ablation table, classic vs agent table, what each tells us, cost
and latency trade-off, limitations, and **"How to explain this in an interview"**: why
BM25 misses rewordings, what vector search adds, what reranking adds (and that the
confidence gate depends on it), why filter questions are database queries, why the tools
have fixed schemas, and how the decline guarantee survives the agent. README gets a v2
section with the headline numbers.

## Decisions settled after the builder check (builder's calls, marked as such)

1. **Agent `contexts` and hit@k (call).** One context entry per search chunk and one per
   stats row, never one blob per tool call. Search chunks are passed through verbatim
   (they already start with `"<name>: "` or `"<name> (<version> Pokedex entry): "`).
   Stats rows are formatted to start with `"<name>: "` too, so `scoring.retrieval_hit`
   works unchanged and **a stats row counts as a hit**: it is the target Pokémon's data.
2. **Decline guarantee in agent mode (call; protects the main anti-goal).** Three layers:
   - `search_pokedex` reranks against the **user's original question** (passed in when the
     tools are built), not the model's rewritten query, so the Phase 2 gate keeps its
     meaning. The model's query still drives retrieval.
   - **Code-level guard:** if no tool call in the loop returned any data (every search was
     gated and every stats query was empty or invalid), the agent returns the decline
     sentence without asking the model to answer.
   - The agent prompt's decline instruction, as in Phase 2.
3. **If the agent misses a classic floor on the 88 set (call).** Up to two prompt/tool
   revisions, each a new versioned prompt (`agent_prompt_v2.txt`...) logged in the prompt
   changelog. If it still misses, the regression is reported as-is, the agent ships
   opt-in, and CI only gates what it actually passes. Floors are never lowered to make it
   pass.
4. **Who runs the paid eval runs (call).** The builder runs them, one at a time, never in
   parallel. They're network-bound (OpenAI) with a small CPU reranker (~1–2 GB RAM). If
   Tanmay reports the MLX session is training, heavy runs pause until it's done.

## Left to the builder

- Exact hard-set questions (within the categories, constraints and sizes above).
- Exact `query_stats` argument names and output formatting.
- How `use_reranker=False` and the retrieval modes are wired, as long as the classic
  pipeline's default behavior is byte-for-byte unchanged.
- Gate floor values (from measured runs, documented).
