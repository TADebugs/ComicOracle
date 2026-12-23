# ComicOracle Architecture — v2 (classic RAG + agent mode)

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
### Agent mode (v2, opt-in)

The classic pipeline above runs on every question by default. With the sidebar's
**Agent mode (v2)** toggle on, `answer_with_agent` runs instead:

```
User question ──▶ gpt-4o-mini with two tools bound (agent_prompt_v1.txt)
                        │  picks a tool, reads the result, may call again
                        │  (at most MAX_MODEL_CALLS = 5 model calls)
        ┌───────────────┴────────────────┐
        ▼                                ▼
  search_pokedex(query)            query_stats(type, generation, min_stat,
  hybrid retrieval with the        max_stat, sort_by, evolution_family_of, …)
  model's query, reranked          exact filter / sort over a 200-row table
  against the USER's question      built from data/raw (src/agent/stats_table.py)
  (same 0.0 confidence gate)       rows formatted "<name>: Fire-type, Speed 100, …"
        └───────────────┬────────────────┘
                        ▼
        results numbered [1..n] across all calls, fed back to the model
                        │
        ┌───────────────┴──────────────────────────────┐
        ▼                                              ▼
  no tool returned data, or the              agent's own draft is discarded;
  model hit 5 calls → decline sentence        a separate call with qa_prompt_v2
  (code guard, no answer call)                answers from the evidence blocks
                                              (each tool's query, match count,
                                              numbered rows), citing [n]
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

    E -. "agent mode (v2)" .-> AG["🧠 gpt-4o-mini agent<br/>≤ 5 model calls"]
    AG --> T1["search_pokedex<br/>hybrid + rerank vs. user question"]
    AG --> T2["query_stats<br/>exact filters over 200-row table"]
    D -.-> T1
    T1 --> AG
    T2 --> AG
    AG --> GUARD{"Any tool<br/>returned data?"}
    GUARD -->|"no"| K
    GUARD -->|"yes"| M
    M -.-> O["📈 Langfuse trace<br/>(retrieval · rerank · generation)"]
    M -.-> P["📊 Metrics JSONL<br/>p50/p95 · cost · coverage"]

    subgraph EVAL["Offline evaluation (eval/)"]
        G1[("🥇 Golden set<br/>88 Q, from raw PokeAPI")] --> R1["run_eval.py<br/>--pipeline classic|agent<br/>--retrieval-mode"]
        G2[("🧗 Hard set<br/>28 Q: filter · superlative ·<br/>multi-hop · paraphrase")] --> R1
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
    class J,GUARD decision
    class AG,T1,T2 retrieval
    class K,L,M output
    class O,P,G1,G2,R1,R2,R3 process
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
| `src/retrieval/modes.py` | The four ablation configurations (`vector`, `bm25`, `hybrid`, `hybrid_rerank`): `build_retriever(mode, …)` and `uses_reranker(mode)`. Only `hybrid_rerank` is the production pipeline. |
| `src/agent/stats_table.py` | Builds one row per Pokémon from `data/raw` (types, generation, six base stats, height, weight, habitat, egg groups, evolution family) and formats each as `"<name>: …"` so a row counts as a retrieved context in eval. |
| `src/agent/tools.py` | `query_stats` (validated filter / sort / limit over the rows; bad arguments come back as an error the model can read, not an exception) and `search_pokedex` (hybrid retrieval + rerank scored against the user's original question). `TOOL_SCHEMAS` are the OpenAI function schemas; `original_question` is never exposed to the model. |
| `src/agent/agent.py` | `answer_with_agent`: the tool-calling loop (≤ 5 model calls) that gathers evidence, global [n] numbering of tool results, the no-data / max-calls decline guard, then a separate answer call with the classic strict prompt (`qa_prompt_v2`) over the evidence, summed token usage for metrics and cost, and one Langfuse trace per request (`trace_agent_request`: a span per tool call). |
| `prompts/agent_prompt_v1.txt`, `agent_prompt_v2.txt` | The agent's gathering prompt (v2 active): when to use each tool, Generation I scoping, the data's coverage (#1–#200), answer only what the results state. The final answer is written with `qa_prompt_v2.txt`. |
| `app.py` | Streamlit UI. Builds the vector store, hybrid retriever, reranker model and stats table once via `st.cache_resource`, then calls `answer_question` per question, or `answer_with_agent` when the sidebar's **Agent mode (v2)** toggle is on (with a "Tools used: …" caption). A "📊 Metrics" expander renders the metrics summary. |
| `eval/build_hard_dataset.py` | Builds `eval/golden_hard.json` (28 items: filter, superlative, multi-hop, paraphrase, unanswerable) from the same raw cache: questions one retrieval of 5 chunks can't answer. |
| `eval/v2_report.py` | Generates every results table in `docs/v2-decisions.md` from `eval/results/`, so no number there is typed by hand. |
| `eval/build_golden_dataset.py` | Builds `eval/golden_dataset.json` (88 items, 11 categories) from the cached raw PokeAPI JSON, so reference answers never come from the system under test. Flavor-text and unanswerable items are hand-written. |
| `eval/scoring.py` | Deterministic scoring: whole-token keyword matching, decline detection, retrieval hit@k, per-category aggregation, and the `check_gate` regression check. |
| `eval/run_eval.py` | Runs the golden set through the real pipeline, adds RAGAS faithfulness / context recall / factual correctness (gpt-4o-mini judge), writes `eval/results/run_<ts>.json`, and with `--gate` exits non-zero when a metric falls below `eval/gate.json`. |
| `.github/workflows/eval.yml` | PR quality gate with a real key (repo secret): classic on the golden set against `eval/gate.json`, then the agent on the golden set (same floors) and on the hard set (`eval/gate_agent_hard.json`). Caches the vector index, raw PokeAPI data and reranker. Separate from the fast, fully mocked `ci.yml`. |

## Data & secrets

- `data/raw/` holds cached raw PokeAPI responses (`pokemon.json`, `species.json`, `pokemon_details.json`). Gitignored — never committed.
- `chroma_db/` (or whatever `CHROMA_PERSIST_DIR` points to) holds the vector index. Gitignored, rebuilt from scratch by `run_ingestion`.
- `.env` holds the OpenAI secret and is gitignored; `.env.example` documents the required/optional keys. PokeAPI itself needs no key. The cross-encoder reranker downloads its weights from Hugging Face on first real use (no key needed, but does need network access).

## Testing

Every component that talks to a network or loads a model (PokeAPI, OpenAI embeddings, OpenAI chat model, the cross-encoder) accepts dependency injection, so `tests/` run entirely against mocks/fakes (`unittest.mock.MagicMock`, `FakeEmbeddings`, `FakeListChatModel`) — no real API keys, network access, or model downloads. BM25 needs none of this to begin with since it's a local statistical index. CI (`.github/workflows/ci.yml`) runs `ruff` + `pytest` with a dummy `OPENAI_API_KEY`. The only jobs that make real API calls are the eval runner and `eval.yml`, deliberately.

## Evaluation

See `docs/phase3-decisions.md` for how the golden set was built, which metrics are used and why, the measured results, and how the CI gate floors were chosen. See `docs/v2-decisions.md` for the retrieval ablation, the classic-vs-agent comparison, and the hard set.
