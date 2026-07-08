# Prompt changelog

Tracks changes to `prompts/qa_prompt_*.txt`. The active version is set by
`PROMPT_VERSION` in `src/generation/qa_chain.py`.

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
