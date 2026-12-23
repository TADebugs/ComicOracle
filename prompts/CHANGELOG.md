# Prompt changelog

Tracks changes to `prompts/qa_prompt_*.txt`. The active version is set by
`PROMPT_VERSION` in `src/generation/qa_chain.py`.

## agent v2 (current, agent mode) — answer only what the data states

**File:** `agent_prompt_v2.txt`.

- **Why:** agent v1 cleared every golden-set floor except decline accuracy: 8/10 against a
  0.9 floor (run `run_20261223T002530Z_agent_…_golden_dataset.json`). Both misses were
  questions that sound answerable but aren't stated in the data. On one, the model invented
  its own criteria and ran a stats query to answer a "who is similar" question. On the other,
  it treated a related fact as the answer. The code guard can't catch this, because the tools
  did return data.
- **Change:** a general rule, not a list of questions. Answer only what the results state
  directly. Don't invent criteria, and don't present a related fact as the answer.
  Deliberately not phrased with any eval question's wording.
- **Also:** `search_pokedex` queries should include the property asked about, not only a
  name. In v1, one answerable question was wrongly declined after the model searched for
  the bare name and the reranker, scoring against the full question, found nothing relevant
  in those results.
- **Also:** states the data's coverage (Pokémon #1–#200). On the hard set, v1 answered a
  question about every Pokémon with the top of our 200 rows, because nothing told it what
  the data covers. Worded as a fact about the system, not with the eval question's wording.
- Revision 1 of the 2 the v2 design allows before reporting a miss honestly.

## agent v1 (agent mode, superseded by agent v2) — tool-calling agent

**File:** `agent_prompt_v1.txt`. Loaded by `src/agent/agent.py` (`AGENT_PROMPT_VERSION`), only in
agent mode; the classic pipeline still loads `qa_prompt_v2.txt`.

- Describes the two tools and when to use each: `query_stats` for filters, superlatives,
  comparisons and exact numbers; `search_pokedex` for descriptions and for working out which
  Pokémon a question means.
- Keeps v2's exact decline sentence, so the agent declines in the same voice as the classic
  pipeline and the code guard (no tool returned data → that same sentence).

## v2 (current) — citation enforcement

**File:** `qa_prompt_v2.txt`

- Replaced the vague "say you don't know" instruction with an exact decline phrase
  (`"I don't have enough information to answer that."`) so the LLM's own refusal wording
  matches the canned message returned by the confidence-threshold skip path
  (`RERANK_CONFIDENCE_THRESHOLD` in `src/generation/qa_chain.py`) — one consistent voice
  regardless of which of the two enforcement layers triggers.
- Explicitly told the model not to use outside knowledge, closing a gap where a
  confident-sounding guess could pass even when the retrieved context was thin.
- Updated branding from "Marvel characters and comics" to "Pokémon using Pokédex data" — a
  leftover from the earlier PokeAPI data-source swap that had been intentionally left
  untouched at the time; fixed here since the file was already being rewritten for citation
  enforcement.

**Why:** Task D (citation enforcement) needed the LLM to decline in a predictable, matchable
way rather than an open-ended "I don't know" in whatever phrasing it happened to choose.

## v1 — original (Phase 1)

**File:** `qa_prompt_v1.txt`

- Original QA prompt shipped with Phase 1: cite sources by bracketed number, decline softly
  ("say you don't know") when sources are insufficient.
- Superseded by v2. Kept for history/rollback, not currently loaded.
