# ComicOracle v2: Retrieval Ablation + Agentic RAG — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a hard eval set, a 4-mode retrieval ablation, and a gpt-4o-mini tool-calling agent (`search_pokedex` + `query_stats`), and measure classic vs agent on both eval sets.

**Architecture:** The classic pipeline (`answer_question`) keeps its default behavior and gains opt-in knobs for the ablation. A new `src/agent/` package builds a structured stats table from `data/raw`, exposes two validated tools, and runs a small bind_tools loop that returns the same dict shape as `answer_question`. `eval/run_eval.py` selects pipeline / retrieval mode / dataset.

**Tech Stack:** Python 3.13, LangChain (`langchain-openai`, `langchain-core`), ChromaDB, rank_bm25, sentence-transformers cross-encoder, RAGAS 0.4.4, Langfuse v5, Streamlit, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-22-v2-agentic-rag-design.md`

## Global Constraints

- Branch `v2-agentic-rag`; no PR or merge to `main` until Tanmay says so.
- Classic pipeline default behavior unchanged: `answer_question(...)` with default args returns exactly what it does today; existing 154 tests keep passing; `eval/gate.json` untouched.
- Decline sentence is `qa_chain.LOW_CONFIDENCE_ANSWER`, verbatim.
- Generation model `qa_chain.GENERATION_MODEL` ("gpt-4o-mini") for both pipelines.
- Hard-set filter/superlative questions scoped to Generation I or a named evolution family (corpus = first 200 ids).
- Reference answers computed from `data/raw/*.json`, never from system output.
- No model-written SQL or code; tool arguments validated; bad input returns an error string, never raises.
- No new dependencies.
- Unit tests fully mocked (no network, no model downloads); only `eval/run_eval.py` runs make real calls.
- Every number in docs comes from a committed `eval/results/*.json` run.
- Paid eval runs one at a time; pause if Tanmay says the MLX session is training.

## Review Focus

- Agent called with a question no tool can answer ("What is Mewtwo's favorite color?") → must return the decline sentence even if `search_pokedex` was called with "Mewtwo" (gate scores the original question). Test in Task 5.
- Model returns a tool call with bad arguments (unknown stat, `limit=500`, unknown type) → tool returns an error string; loop continues. Test in Task 5.
- Model never stops calling tools → loop ends after 5 model calls with the decline sentence. Test in Task 6.
- Stats table row for a Pokémon with no evolution chain or a missing habitat → row still built (fields `None`/empty), formatting doesn't crash. Test in Task 4.
- `use_reranker=False` with zero candidates → returns the decline sentence, no crash. Test in Task 2.

---

### Task 1: Hard question set

**Files:**
- Create: `eval/build_hard_dataset.py`, `eval/golden_hard.json`
- Test: `tests/test_hard_dataset.py`

**Interfaces:**
- Consumes: `eval.build_golden_dataset._load_raw(raw_dir) -> dict`, `_title`, `_join`, `_evolution_info`; `src.ingestion.pokemon_client.extract_*`.
- Produces: `build_hard_dataset(raw: dict) -> list[dict]` (items with the golden schema: `id` "h001"…, `question`, `category`, `target_pokemon` (str | list[str] | None), `should_decline`, `reference`, `expected_keywords`); `python -m eval.build_hard_dataset` writes `eval/golden_hard.json`.

- [ ] **Step 1: Write the failing tests** in `tests/test_hard_dataset.py` against the committed JSON (same style as `tests/test_golden_dataset.py`):
  - `test_hard_set_categories_and_sizes`: categories == {filter, superlative, multi_hop, paraphrase, unanswerable}; counts 6/6/6/6/4; 25 ≤ len ≤ 32.
  - `test_ids_unique_and_prefixed_h`: every id matches `^h\d{3}$`, unique; questions unique.
  - `test_filter_and_superlative_items_are_scoped_to_generation_i_or_a_family`: each filter/superlative question contains "Generation I " or "evolution line".
  - `test_filter_answers_are_small_sets`: filter items have 2 ≤ len(expected_keywords) ≤ 6.
  - `test_unanswerable_items_have_no_keywords_and_decline`.
- [ ] **Step 2: Run** `pytest tests/test_hard_dataset.py -v` → FAIL (file missing).
- [ ] **Step 3: Implement `build_hard_dataset(raw)`**. Filter: (type, stat, threshold) triples chosen so the Gen I result has 2–6 names (verified set: fire/speed>90 → 5; electric/special-attack>100 → 3; grass/attack>90 → 3; psychic/speed>100 → 4; rock/defense>110 → 5; poison/attack>100 → 3). Superlative: max of a stat within a Gen I type (water/attack, fire/special-attack, grass/speed, electric/hp, bug/attack, normal/hp). Multi-hop: heaviest / tallest / fastest within a named evolution family of ≥3 members (references from `_evolution_info` chain + details). Paraphrase: 6 hand-written rewordings with references from raw data (weakness "kryptonite", weight "tip the scales", height "how big", evolution "grow up into", ability "special power", type "element"). Unanswerable: "Which Generation IV Pokémon is the fastest?", "What is Mewtwo's favorite color?", "Which Pokémon has the highest base Speed of all time?", "How many Pokémon does Ash Ketchum own?". Keywords are display names (`_title`).
- [ ] **Step 4: Run** `python -m eval.build_hard_dataset && pytest tests/test_hard_dataset.py -v` → PASS.
- [ ] **Step 5: Commit** `feat(eval): hard question set (filter, superlative, multi-hop, paraphrase)`.

### Task 2: Retrieval modes + optional reranker in the classic pipeline

**Files:**
- Create: `src/retrieval/modes.py`
- Modify: `src/generation/qa_chain.py` (`answer_question`)
- Test: `tests/test_retrieval_modes.py`, `tests/test_qa_chain.py`

**Interfaces:**
- Produces: `RETRIEVAL_MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")`; `build_retriever(mode: str, vector_store, documents: list[Document], k: int) -> Runnable` (vector → `vector_store.as_retriever(k)`, bm25 → `get_bm25_retriever`, hybrid/hybrid_rerank → `get_hybrid_retriever`); `uses_reranker(mode: str) -> bool`; raises `ValueError` on unknown mode.
- Produces: `answer_question(..., use_reranker: bool = True)`. `False`: chunks = first `rerank_k` candidates in retriever order, no gate, `top_rerank_score=None`; zero candidates → decline dict.

- [ ] **Step 1: Failing tests:** `test_build_retriever_returns_expected_type_per_mode`, `test_build_retriever_rejects_unknown_mode`, `test_uses_reranker_only_for_hybrid_rerank`; in `test_qa_chain.py`: `test_answer_question_without_reranker_uses_retriever_order_and_skips_gate` (reranker mock `.predict` never called; contexts == first 2 docs; `top_rerank_score is None`), `test_answer_question_without_reranker_and_no_candidates_declines`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run** `pytest tests -q` → all pass (154 + new).
- [ ] **Step 5: Commit** `feat(retrieval): retrieval modes and optional reranker for ablation`.

### Task 3: Eval runner selects retrieval mode; baseline + ablation runs

**Files:**
- Modify: `eval/run_eval.py`
- Test: `tests/test_run_eval.py`
- Create (by running): `eval/results/*.json`

**Interfaces:**
- Produces: `--retrieval-mode {vector,bm25,hybrid,hybrid_rerank}` (default `hybrid_rerank`), `--pipeline {classic,agent}` (default `classic`; `agent` wired in Task 7); `results_filename(run_id, pipeline, mode, dataset_path) -> str` = `run_<run_id>_<pipeline>_<mode>_<dataset stem>.json`; config block records `pipeline`, `retrieval_mode`.

- [ ] **Step 1: Failing tests:** `test_results_filename_encodes_pipeline_mode_and_dataset` (→ `run_X_classic_bm25_golden_hard.json`); `test_generate_answers_passes_use_reranker_false_for_non_rerank_modes` (monkeypatch `qa_chain.answer_question` and `build_retriever`, assert kwarg).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `pytest tests -q` → PASS.
- [ ] **Step 5: Real runs (paid, sequential):** classic × 4 modes × {golden_dataset, golden_hard}, RAGAS on. Check each prints `RAGAS judge errors: 0`.
- [ ] **Step 6: Commit** code + the 8 result files: `feat(eval): retrieval-mode flag; baseline and ablation runs`.

### Task 4: Structured stats table

**Files:**
- Create: `src/agent/__init__.py`, `src/agent/stats_table.py`
- Test: `tests/test_stats_table.py` (small fixture dicts in the test, shaped like `data/raw`)

**Interfaces:**
- Produces: `STAT_NAMES = ("hp","attack","defense","special-attack","special-defense","speed")`; `build_stats_rows(raw: dict) -> list[dict]` (keys: `name`, `id`, `types: list[str]`, `generation: int | None`, the 6 stats, `height_m`, `weight_kg`, `habitat: str | None`, `egg_groups: list[str]`, `family: list[str]` (evolution chain members, incl. self; `[name]` when no chain)); `format_row(row) -> str` starting with `"<name>: "`; `load_stats_rows(raw_dir: Path = Path("data/raw")) -> list[dict]` (uses `eval.build_golden_dataset._load_raw`).

- [ ] **Step 1: Failing tests:** `test_build_stats_rows_extracts_types_generation_stats_and_family` (generation "generation-i" → 1), `test_row_without_evolution_chain_or_habitat_still_builds` (Review Focus), `test_format_row_starts_with_name_prefix_for_hit_scoring`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(agent): structured stats table from cached PokeAPI data`.

### Task 5: Agent tools

**Files:**
- Create: `src/agent/tools.py`
- Test: `tests/test_agent_tools.py`

**Interfaces:**
- Consumes: `build_stats_rows`/`format_row` (Task 4); `rerank`, `RERANK_CONFIDENCE_THRESHOLD`, `RERANK_K`.
- Produces:
  - `query_stats(rows, *, type=None, generation=None, habitat=None, egg_group=None, evolution_family_of=None, names=None, min_stat=None, max_stat=None, sort_by=None, descending=True, limit=10) -> ToolResult` where `min_stat`/`max_stat` are `{"stat": str, "value": int}`; `sort_by` ∈ STAT_NAMES ∪ {"height_m","weight_kg"}; `limit` 1–20.
  - `search_pokedex(query, *, original_question, retriever, reranker_model) -> ToolResult` — retrieve with `query`, rerank scored against `original_question`; all scores below threshold → no items, text "No relevant Pokédex entries found."
  - `ToolResult = TypedDict(text: str, contexts: list[str], sources: list[dict], has_data: bool, error: str | None)`.
  - `TOOL_SCHEMAS: list[dict]` (OpenAI function schemas for both tools, the args above, `original_question` NOT exposed).

- [ ] **Step 1: Failing tests:** `test_query_stats_filters_by_type_generation_and_min_stat`, `test_query_stats_sorts_and_limits`, `test_query_stats_evolution_family_of`, `test_query_stats_unknown_stat_returns_error_not_exception`, `test_query_stats_limit_out_of_range_returns_error`, `test_query_stats_unknown_type_returns_error`, `test_query_stats_no_matches_has_data_false`, `test_search_pokedex_reranks_against_original_question_not_query` (fake reranker records pairs; assert query text == original_question), `test_search_pokedex_all_below_threshold_returns_no_data` (Review Focus: Mewtwo), `test_tool_schemas_hide_original_question`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(agent): search_pokedex and query_stats tools with validation`.

### Task 6: Agent loop

**Files:**
- Create: `src/agent/agent.py`, `prompts/agent_prompt_v1.txt`
- Modify: `prompts/CHANGELOG.md`, `src/observability/tracing.py` (add `trace_agent_request`)
- Test: `tests/test_agent.py`, `tests/test_tracing.py`

**Interfaces:**
- Consumes: Task 5 tools; `record_qa_metrics`, `compute_cost_usd`.
- Produces: `AGENT_PROMPT_VERSION = "v1"`, `MAX_MODEL_CALLS = 5`; `answer_with_agent(vector_store, question, *, llm=None, retriever=None, reranker_model=None, stats_rows=None, langfuse_client=None, metrics_log_path=None) -> dict` with keys `answer`, `sources`, `contexts`, `top_rerank_score` (max over searches or None), `tool_calls: list[{"name","args","has_data"}]`. `llm` must support `.bind_tools(TOOL_SCHEMAS)`. Token usage summed across calls for metrics/cost. Decline when: no tool call returned data (code guard), model hits `MAX_MODEL_CALLS`, or model says so. `trace_agent_request(client, question, tool_calls, answer, token_usage, model)`: root span + one span per tool call + generation.

- [ ] **Step 1: Failing tests** (fake LLM: a small class with `bind_tools(self, tools) -> self` and `invoke(messages)` returning a scripted list of `AIMessage`s with `tool_calls`): `test_agent_runs_query_stats_then_answers_with_contexts_from_rows`, `test_agent_declines_when_no_tool_returned_data_without_final_model_answer` (Review Focus), `test_agent_declines_after_max_model_calls` (Review Focus), `test_agent_recovers_after_tool_error` (bad args then good args), `test_agent_sums_token_usage_into_metrics_record`, `test_trace_agent_request_creates_span_per_tool_call`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (system prompt: use only tool results, cite as [n], prefer `query_stats` for filter/compare/superlative questions and `search_pokedex` for descriptions and Pokédex text, scope to Generation I when asked, otherwise reply with the exact decline sentence). **Step 4: Run** `pytest tests -q` → PASS.
- [ ] **Step 5: Commit** `feat(agent): tool-calling agent loop with decline guard, tracing and metrics`.

### Task 7: Agent evaluation, gate, CI

**Files:**
- Modify: `eval/run_eval.py` (`--pipeline agent` → `answer_with_agent`; summary adds `avg_tool_calls`), `.github/workflows/eval.yml`
- Create: `eval/gate_agent_hard.json`, `eval/results/*agent*.json`
- Test: `tests/test_run_eval.py`

- [ ] **Step 1: Failing test:** `test_generate_answers_agent_pipeline_calls_answer_with_agent` (monkeypatched).
- [ ] **Step 2: Run → FAIL; Step 3: Implement; Step 4: Run → PASS.**
- [ ] **Step 5: Real runs (sequential):** agent × {golden_dataset, golden_hard} × 2 runs. Agent on golden_dataset must pass `eval/gate.json` (`--gate`); if not, apply the spec's policy (≤2 versioned prompt revisions, then report honestly).
- [ ] **Step 6:** Write `eval/gate_agent_hard.json` with floors a few points under the lower agent hard-set run (same metrics as `gate.json`).
- [ ] **Step 7:** `eval.yml`: cache path becomes `chroma_db` + `data/raw` (same key); after the classic gate step add `python -m eval.run_eval --pipeline agent --gate eval/gate.json --output-dir eval-results` and `python -m eval.run_eval --pipeline agent --dataset eval/golden_hard.json --gate eval/gate_agent_hard.json --output-dir eval-results`; timeout-minutes 30 → 60.
- [ ] **Step 8: Commit** `feat(eval): agent pipeline evaluation, hard-set gate, CI steps`.

### Task 8: App toggle

**Files:** Modify `app.py`; Test: headless check via `streamlit.testing.v1.AppTest` (manual, real key).
- [ ] **Step 1:** Sidebar `st.toggle("Agent mode (v2)")`; when on, call `answer_with_agent` with cached resources + cached `load_stats_rows()`; show `Tools used: …` caption from `tool_calls`.
- [ ] **Step 2: Verify** with AppTest: toggle on, ask "Which Generation I Fire-type Pokémon have a base Speed above 90?" → answer lists the 5 names, caption shows `query_stats`, no exceptions.
- [ ] **Step 3: Commit** `feat(app): agent mode toggle`.

### Task 9: Docs

**Files:** Create `docs/v2-decisions.md`; Modify `README.md`, `docs/JOURNEY.md`, `docs/architecture.md`.
- [ ] **Step 1:** `v2-decisions.md`: ablation table (4 modes × 2 sets: faithfulness, factual correctness, keyword accuracy, hit@5, decline accuracy, p50 latency), classic vs agent table (both sets + cost/question + avg tool calls), findings, limitations, gate rationale, and "How to explain this in an interview". Every number generated from `eval/results` by a small script, not typed.
- [ ] **Step 2:** README v2 section with headline numbers; JOURNEY v2 results; architecture diagram adds the agent path.
- [ ] **Step 3:** `pytest -q`, `ruff check src tests app.py eval` clean; commit; push branch (no PR).
