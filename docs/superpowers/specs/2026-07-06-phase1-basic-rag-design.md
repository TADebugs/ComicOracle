# ComicOracle — Phase 1 Design: Basic RAG

**Date:** 2026-07-06
**Status:** Approved
**Scope:** Phase 1 only (of 3). Phase 2 (hybrid retrieval, reranking, citation enforcement) and Phase 3 (observability, eval, CI gating) are out of scope here and will get their own specs.

> **Addendum (2026-07-07):** The Marvel Developer API portal was down/redirecting during implementation, so the data source below was swapped to [PokeAPI](https://pokeapi.co) (free, no key). Only the ingestion layer (`marvel_client.py` → `pokemon_client.py`, `document_builder.py`) and `.env.example`/README/architecture docs changed; the "Decisions from brainstorming" section below is kept as the historical record of what was originally approved. See `docs/architecture.md` for the current, accurate pipeline.

## Goal

Build a working end-to-end RAG pipeline that can answer questions about Marvel characters and comics, with citations, using the Marvel Developer API as the only data source. Optimized for learning: each file should have one clear job, in plain language a 2nd-year IT student can follow.

## Decisions from brainstorming

- **Corpus scope: Marvel-only.** The Marvel Developer API has no DC data. "DC" in the project name is aspirational branding; a DC source (wiki scrape, different API) would be a separate future project, not part of Phase 1.
- **LLM/embeddings provider: OpenAI.** `gpt-4o-mini` for generation, `text-embedding-3-small` for embeddings. Cheap, well-supported by LangChain and (later) RAGAS.
- **Corpus content: Characters + Comics.** Character description fields in the Marvel API are frequently empty, so comics (which have real blurbs) are the main source of answerable text; characters mainly contribute names/aliases/identity info. Series and events are excluded from Phase 1 to keep the corpus and API-call budget manageable.
- **Interface: Streamlit UI.** A simple web chat UI (`app.py`) for asking questions and seeing answers + citations, rather than a bare CLI.
- **Raw data caching: yes.** Ingestion fetches from the Marvel API once and caches raw JSON to `data/raw/` before chunking/embedding. This avoids hitting Marvel's rate limits repeatedly during development and makes re-chunking/re-embedding reproducible without new API calls.
  - **`data/raw/` must be excluded via `.gitignore`** — it contains cached Marvel API responses and must never be pushed to GitHub.
- **Corpus size:** default 200 characters (configurable via `.env` as `CHARACTER_LIMIT`), plus the comics associated with those characters.

## Architecture

```
Marvel API ──▶ [ingestion] ──▶ raw JSON cache (data/raw/, gitignored) ──▶ chunked Documents ──▶ [ChromaDB]
                                                                                                      │
User question ──▶ [Streamlit UI] ──▶ [retriever: top-k] ──▶ [generation chain] ──▶ Answer + citations
```

## Components

| File | Purpose |
|---|---|
| `src/ingestion/marvel_client.py` | Talks to the Marvel API (public/private key auth hash, pagination, retry on rate limit). Fetches characters and comics. |
| `src/ingestion/document_builder.py` | Converts raw API JSON into LangChain `Document` objects with metadata (`name`, `id`, `type`, `source_url`). |
| `src/ingestion/chunker.py` | Splits documents into ~600-token chunks with 100-token overlap, using `RecursiveCharacterTextSplitter` with a `tiktoken`-based length function. |
| `src/ingestion/run_ingestion.py` | Orchestrates the full pipeline: fetch → cache raw JSON → build documents → chunk → embed → store in Chroma. Run once (or re-run) as a script to build/rebuild the index. |
| `src/retrieval/vector_store.py` | Wraps a persistent ChromaDB client + OpenAI embeddings; creates or loads the collection. |
| `src/retrieval/retriever.py` | Top-k similarity search wrapper over the vector store. |
| `src/generation/qa_chain.py` | LangChain chain: question + retrieved chunks → prompt → LLM → answer with citations. |
| `prompts/qa_prompt.txt` | The versioned prompt template (kept separate from code so Phase 2 can add versioning on top). |
| `src/config.py` | Loads settings from `.env` via `pydantic-settings` (API keys, model names, chunk size, persist dir, character limit). |
| `app.py` | Streamlit UI: question box → retriever + qa_chain → renders answer + source citations. |
| `tests/test_chunker.py` | Unit tests for chunk boundaries and metadata propagation. |
| `tests/test_marvel_client.py` | Unit tests for the Marvel client with mocked HTTP responses (no real network/API key needed). |
| `tests/test_qa_chain.py` | Unit tests that the chain assembles prompts/citations correctly, with a mocked LLM. |
| `.github/workflows/ci.yml` | On push/PR: install deps, run `ruff` lint + `pytest`. All tests mocked — CI needs no real API keys. |

**requirements.txt**: `langchain`, `langchain-openai`, `langchain-community`, `chromadb`, `tiktoken`, `python-dotenv`, `pydantic-settings`, `requests`, `streamlit`, `pytest`, `ruff`.

**.env keys**: `MARVEL_PUBLIC_KEY`, `MARVEL_PRIVATE_KEY`, `OPENAI_API_KEY`, `CHROMA_PERSIST_DIR`, `CHARACTER_LIMIT`.

## Data & secrets hygiene

- `.gitignore` must exclude: `data/raw/` (cached Marvel API JSON), `.env` (real secrets), `chroma_db/` or whatever `CHROMA_PERSIST_DIR` resolves to (local vector index — regeneratable, shouldn't bloat the repo), standard Python artifacts (`__pycache__/`, `*.pyc`, `venv/`, `.pytest_cache/`).
- `.env.example` documents every key above with placeholder values and a comment on where to get them (Marvel keys from developer.marvel.com, OpenAI key from platform.openai.com).

## Testing approach

Unit tests mock the Marvel API (HTTP layer) and the OpenAI calls, so CI can run without real credentials or cost. No live-API integration test in Phase 1 — end-to-end correctness against real data is a Phase 3 (golden eval / RAGAS) concern.

## Documentation

`docs/architecture.md` is kept in sync with the implementation as Phase 1 is built — updated alongside code changes, not as an afterthought at the end.
