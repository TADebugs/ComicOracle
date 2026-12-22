# ComicOracle Architecture — Phase 3 (Observability + Evaluation)

> **Data source note:** Phase 1 originally targeted the Marvel Developer API. That portal was down/redirecting during development, so the data source was swapped to [PokeAPI](https://pokeapi.co) (free, no API key required, no signup).

## Pipeline

```
PokeAPI ──▶ PokemonClient ──▶ raw JSON cache (data/raw/, gitignored)
   (/pokemon list, /pokemon/{id}, /pokemon-species/{id})
                                       │
                                       ▼
                build_character_documents (identity: flavor text + type/
                physical/ability/stat sentences)
                build_comic_documents (one doc per game-version flavor text)
                                       │
                                       ▼
                              chunk_documents (600 tokens / 100 overlap)
                                       │
                                       ▼
                         ChromaDB (get_vector_store, OpenAI embeddings)

User question ──▶ Streamlit UI (app.py)
                        │
                        ▼
              hybrid retriever — top 15 candidates
        ┌─────────────┴──────────────┐
        ▼                            ▼
  vector search (Chroma)       BM25 (rank_bm25)
        └─────────────┬──────────────┘
                       ▼
      EnsembleRetriever — reciprocal rank fusion, 0.5 / 0.5
                       │
                       ▼
      cross-encoder reranker — top 5 by score
      (cross-encoder/ms-marco-MiniLM-L-6-v2)
                       │
                       ▼
      citation-enforcement gate — do all 5 scores fall
      below RERANK_CONFIDENCE_THRESHOLD (0.0)?
             │                          │
            yes                         no
             │                          │
             ▼                          ▼
  "I don't have enough          gpt-4o-mini + qa_prompt_v2.txt
   information to answer                │
   that." (no LLM call)                 ▼
             │              {"answer": ..., "sources": [...]}
             └──────────────────────────┘
```
## Flowchart
```mermaid
flowchart TB
    A[("🔴 PokeAPI")] --> T["type"]
    A --> S["stats"]
    A --> AB["abilities"]
    A --> FT["flavor text"]
    A --> EV["evolution · moves ·<br/>matchups · egg/habitat/gen"]

    T --> B["Document Builder"]
    S --> B
    AB --> B
    FT --> B
    EV --> B

    B --> C["Chunker<br/>600 tok / 100 overlap"]
    C --> D[("💾 ChromaDB")]

    E["👤 User Question"] --> F["🔍 Vector Search"]
    E --> G["🔤 BM25 Keyword Search"]
    D -.-> F
    D -.-> G
    F --> H["⚡ Ensemble<br/>Reciprocal Rank Fusion"]
    G --> H
    H --> I["🎯 Cross-Encoder Rerank<br/>top 15 → top 5"]
    I --> J{"Confidence<br/>Gate"}
    J -->|"low score"| K["❌ Decline to answer"]
    J -->|"high score"| L["🤖 gpt-4o-mini<br/>versioned prompt"]
    L --> M["✅ Answer + Citations"]
    K --> M

    M -.-> O["📈 Langfuse trace<br/>(retrieval · rerank · generation)"]
    M -.-> P["📊 Metrics JSONL<br/>p50/p95 · cost · coverage"]

    subgraph EVAL["Offline evaluation (eval/)"]
        G1[("🥇 Golden set<br/>80 Q, from raw PokeAPI")] --> R1["run_eval.py<br/>real pipeline"]
        R1 --> R2["Deterministic: keyword ·<br/>decline · hit@k"]
        R1 --> R3["RAGAS judge: faithfulness ·<br/>context recall · factual corr."]
        R2 --> GATE{"CI gate<br/>eval/gate.json"}
        R3 --> GATE
    end

    classDef source fill:#0c4a6e,stroke:#0ea5e9,color:#e0f2fe
    classDef field fill:#334155,stroke:#94a3b8,color:#e2e8f0
    classDef process fill:#312e81,stroke:#6366f1,color:#e0e7ff
    classDef retrieval fill:#14532d,stroke:#22c55e,color:#dcfce7
    classDef decision fill:#450a0a,stroke:#ef4444,color:#fecaca
    classDef output fill:#78350f,stroke:#f59e0b,color:#fef3c7

    class A source
    class T,S,AB,FT,EV field
    class B,C process
    class D,F,G,H,I retrieval
    class J decision
    class K,L,M output
    class O,P,G1,R1,R2,R3 process
    class GATE decision
```
## Components

| File | Responsibility |
|---|---|
| `src/config.py` | Loads `Settings` from `.env` (OpenAI key, model config, chunk/corpus limits). No API key needed for PokeAPI. |
| `src/ingestion/pokemon_client.py` | Unauthenticated PokeAPI client (`/pokemon` list, `/pokemon/{id}` for types/abilities/stats/height/weight, `/pokemon-species/{id}` for Pokédex flavor text) with retry/backoff on 429/5xx. Also exposes `extract_pokemon_*` helpers that parse each raw response shape. |
| `src/ingestion/document_builder.py` | Converts raw PokeAPI JSON into LangChain `Document`s. `build_character_documents` builds one identity document per Pokémon: its first English flavor text plus type, height/weight, ability, and base-stat sentences, each independently retrievable. `build_comic_documents` builds one document per additional English flavor text entry (one per game version) — this plays the role Marvel's "per-character comics" played. |
| `src/ingestion/chunker.py` | Splits documents into ~600-token chunks with 100-token overlap. |
| `src/ingestion/run_ingestion.py` | Orchestrates fetch → cache → build → chunk → embed → store, resetting the Chroma collection first so reruns rebuild rather than duplicate. Entry point: `python -m src.ingestion.run_ingestion`. |
| `src/retrieval/vector_store.py` | ChromaDB-backed vector store wrapper (persistent, OpenAI embeddings). |
| `src/retrieval/hybrid_retriever.py` | `load_all_documents` pulls the full corpus out of Chroma so BM25 can build an in-memory index; `get_bm25_retriever` wraps `BM25Retriever`; `get_hybrid_retriever` combines an injected vector retriever with BM25 via `EnsembleRetriever` (reciprocal rank fusion). |
| `src/retrieval/reranker.py` | `rerank` scores (query, chunk) pairs with a Sentence Transformers cross-encoder and returns `(Document, score)` pairs sorted descending, truncated to `top_k`. Model loading is lazy so importing this module (and running its mocked tests) never pays the torch/transformers cost. |
| `src/generation/qa_chain.py` | Retrieves top `RETRIEVAL_K` candidates via the hybrid retriever, reranks to `RERANK_K`, applies the citation-enforcement confidence gate, then (if it passes) builds the prompt and calls the LLM. Returns answer + deduped source citations. |
| `prompts/qa_prompt_v1.txt`, `qa_prompt_v2.txt`, `CHANGELOG.md` | Versioned prompt templates. `PROMPT_VERSION` in `qa_chain.py` selects the active one; the changelog documents what changed between versions and why. |
| `src/observability/tracing.py` | Best-effort Langfuse tracing: one `answer_question` trace with nested `hybrid_retrieval` (which sub-retriever found each chunk), `rerank` (scores) and `generation` (prompt, tokens) observations. Disabled when `LANGFUSE_*` keys are unset; a tracing failure is logged and never breaks the answer. |
| `src/observability/metrics.py` | Appends one JSONL record per request (latency, token usage, cost, declined, error) and summarizes p50/p95 latency, average cost, citation coverage and failure rate. Unlike tracing, a real pipeline error is recorded *and re-raised*. |
| `app.py` | Streamlit UI. Builds the vector store, hybrid retriever, and reranker model once via `st.cache_resource`, then calls `answer_question` per question. A "📊 Metrics" expander renders the metrics summary. |
| `eval/build_golden_dataset.py` | Builds `eval/golden_dataset.json` (80 items, 10 categories) from the cached raw PokeAPI JSON, so reference answers never come from the system under test. Flavor-text and unanswerable items are hand-written. |
| `eval/scoring.py` | Deterministic scoring: whole-token keyword matching, decline detection, retrieval hit@k, per-category aggregation, and the `check_gate` regression check. |
| `eval/run_eval.py` | Runs the golden set through the real pipeline, adds RAGAS faithfulness / context recall / factual correctness (gpt-4o-mini judge), writes `eval/results/run_<ts>.json`, and with `--gate` exits non-zero when a metric falls below `eval/gate.json`. |
| `.github/workflows/eval.yml` | PR quality gate: runs `run_eval.py --gate` with a real key (repo secret), caching the vector index and reranker. Separate from the fast, fully mocked `ci.yml`. |

## Data & secrets

- `data/raw/` holds cached raw PokeAPI responses (`pokemon.json`, `species.json`, `pokemon_details.json`). Gitignored — never committed.
- `chroma_db/` (or whatever `CHROMA_PERSIST_DIR` points to) holds the vector index. Gitignored, rebuilt from scratch by `run_ingestion`.
- `.env` holds the OpenAI secret and is gitignored; `.env.example` documents the required/optional keys. PokeAPI itself needs no key. The cross-encoder reranker downloads its weights from Hugging Face on first real use (no key needed, but does need network access).

## Testing

Every component that talks to a network or loads a model (PokeAPI, OpenAI embeddings, OpenAI chat model, the cross-encoder) accepts dependency injection, so `tests/` run entirely against mocks/fakes (`unittest.mock.MagicMock`, `FakeEmbeddings`, `FakeListChatModel`) — no real API keys, network access, or model downloads. BM25 needs none of this to begin with since it's a local statistical index. CI (`.github/workflows/ci.yml`) runs `ruff` + `pytest` with a dummy `OPENAI_API_KEY`. The only jobs that make real API calls are the eval runner and `eval.yml`, deliberately.

## Evaluation

See `docs/phase3-decisions.md` for how the golden set was built, which metrics are used and why, the measured results, and how the CI gate floors were chosen.
