# ComicOracle

A Retrieval-Augmented Generation (RAG) application that answers questions about Pokémon, built as a learning project for production-grade RAG patterns.

The [website](https://comicoracle.tanmaydesai.xyz) is a static case study with the v1/v2 map, a battle game, and an
[eval replay](https://comicoracle.tanmaydesai.xyz/replay.html) that shows 10 recorded questions answered by classic RAG and the agent
side by side. It makes no API calls.

> **Note:** Phase 1 originally targeted the Marvel Developer API, but that portal was down/redirecting during development, so the data source was swapped to [PokeAPI](https://pokeapi.co) (free, no API key required). See `docs/architecture.md` for details.

## How it works: v1 (classic RAG) vs v2 (agent mode)

**v1, classic hybrid RAG** (the default). Every question takes the same fixed path: find the
5 most relevant text chunks, then answer from them. If nothing relevant is found, it declines
instead of guessing.

```mermaid
flowchart TB
    Q1(["💬 Question"]) --> R1["🔍 Hybrid retrieval<br/>vector + BM25 → top 15"]
    R1 --> RR1["🎯 Cross-encoder rerank<br/>top 15 → top 5"]
    RR1 --> G1{"Relevant?<br/>top score ≥ 0.0"}
    G1 -- no --> D1(["🚫 Decline<br/>I don't have enough information"])
    G1 -- yes --> GEN1["✍️ gpt-4o-mini<br/>answers from the 5 chunks, cites [n]"]
    GEN1 --> A1(["✅ Answer + sources"])

    classDef query fill:#ea580c,stroke:#fb923c,color:#fff
    classDef step fill:#1e293b,stroke:#94a3b8,color:#f1f5f9
    classDef check fill:#166534,stroke:#86efac,color:#f0fdf4
    classDef decline fill:#7f1d1d,stroke:#f87171,color:#fee2e2
    classDef answer fill:#15803d,stroke:#4ade80,color:#fff
    class Q1 query
    class R1,RR1,GEN1 step
    class G1 check
    class D1 decline
    class A1 answer
```

**v2, agentic RAG** (opt-in: the "Agent mode (v2)" toggle in the sidebar). gpt-4o-mini
decides which tool fits the question, reads the results, and can call again. Once it has
gathered enough, a separate call with the classic strict prompt writes the answer from the
evidence alone. `query_stats` is there because questions like "which Gen I Fire-types have Speed
above 90?" spread the answer across many Pokémon, and a fixed 5-chunk retrieval can't
collect it. On the v2 hard question set, classic RAG scored 0% on those filter questions.

```mermaid
flowchart TB
    Q2(["💬 Question"]) --> AG["🧠 gpt-4o-mini agent<br/>reads the question, picks a tool<br/>(max 5 model calls)"]
    AG -- "descriptions,<br/>Pokédex text" --> SP["🔍 search_pokedex<br/>hybrid retrieval + rerank,<br/>scored against the user's question"]
    AG -- "filters, highest / lowest,<br/>exact numbers" --> QS["📊 query_stats<br/>exact filter / sort over<br/>all 200 Pokémon rows"]
    SP --> REL{"Relevant?<br/>top score ≥ 0.0"}
    REL -- no --> NONE["nothing found"]
    REL -- yes --> EVI["📎 numbered results [1..n]"]
    QS --> EVI
    EVI -. "read results,<br/>call again or stop" .-> AG
    NONE -.-> AG
    AG -- "stops calling tools" -----> CHK{"Any tool returned data,<br/>within 5 calls?"}
    CHK -- no --> D2(["🚫 Decline<br/>(code guard)"])
    CHK -- yes --> ANS["✍️ Separate answer call<br/>classic strict prompt over the<br/>evidence only (no tools)"]
    ANS --> A2(["✅ Answer cites [n] + sources"])

    classDef query fill:#ea580c,stroke:#fb923c,color:#fff
    classDef step fill:#1e293b,stroke:#94a3b8,color:#f1f5f9
    classDef agent fill:#312e81,stroke:#818cf8,color:#e0e7ff
    classDef tool fill:#14532d,stroke:#4ade80,color:#dcfce7
    classDef check fill:#166534,stroke:#86efac,color:#f0fdf4
    classDef decline fill:#7f1d1d,stroke:#f87171,color:#fee2e2
    classDef answer fill:#15803d,stroke:#4ade80,color:#fff
    class Q2 query
    class NONE,EVI,ANS step
    class AG agent
    class SP,QS tool
    class REL,CHK check
    class D2 decline
    class A2 answer
```

What v2 leaves out on purpose: there's no web search and no "ask the LLM from memory"
fallback. Every answer has to come from the Pokédex data and cite it. If the tools find
nothing, it declines. Details: [`docs/architecture.md`](docs/architecture.md),
[`docs/v2-decisions.md`](docs/v2-decisions.md).

## v2: retrieval ablation + agent mode

Using the Phase 3 eval harness to question earlier decisions, then fix what it found. All
numbers are real runs (gpt-4o-mini generator and judge); tables are generated from
`eval/results/` by `eval/v2_report.py`. Full write-up: [`docs/v2-decisions.md`](docs/v2-decisions.md).

| | classic (hybrid + rerank) | agent mode (shipped) |
|---|---|---|
| Hard set (28 Qs: filter, highest, multi-step, reworded): keyword accuracy | 20.8% | **85.4%** |
| Hard set: factual correctness | 0.32 | **0.80** |
| Hard set filter questions | 0% | 83% |
| Original 88 Qs: keyword accuracy | 97.4% | 96.8% |
| Original 88 Qs: unanswerable declined | 10/10 | 9/10: passes the CI floor (9), **misses the design target of 10/10** |
| p50 latency | 1.5 s | 3.4 s |
| Cost per question | $0.00012 | $0.00044 |

- **Retrieval ablation:** on the original 88 questions, vector search alone tied the full
  hybrid + rerank pipeline (97.4% / 100% hit@5). BM25 added nothing measurable on this data.
- **Hard question set** (`eval/golden_hard.json`): classic RAG scored 0% on filter
  questions, because the answer is spread across many Pokémon and retrieval hands over 5 chunks.
- **Agent mode:** gpt-4o-mini gathers evidence with `search_pokedex` and `query_stats`
  (exact filters over all 200 rows), then the classic strict prompt writes the answer.
  It's opt-in in the app and gated in CI on both question sets. Known gaps (all in the write-up):
  it answers one unanswerable golden question ("Pikachu's favorite food") in every run, and
  its prompt rules came from eval failures, so its decline numbers aren't a held-out result.

## Phase 3: Observability + Evaluation

**Results** on an 88-question golden set, two full runs (gpt-4o-mini as generator and judge; details in [`docs/phase3-decisions.md`](docs/phase3-decisions.md)):

| Metric | Run 1 | Run 2 |
|---|---|---|
| Faithfulness (RAGAS) | 0.983 | 0.989 |
| Factual correctness, F1 (RAGAS) | 0.921 | 0.936 |
| Context recall (RAGAS) | 1.000 | 1.000 |
| Retrieval hit@5 | 100% | 100% |
| Declined all 10 unanswerable questions | 10/10 | 10/10 |
| Wrongly declined answerable questions | 0/78 | 0/78 |
| p50 / p95 latency | 1.5 / 2.2 s | 1.5 / 2.0 s |
| Generation cost per answered question | $0.00012 | $0.00012 |

- **Golden dataset** (`eval/golden_dataset.json`): 88 questions in 11 categories (types, stats, abilities, evolution, moves, matchups, two-Pokémon comparisons, Pokédex text, and 10 unanswerable ones, including real Pokémon that were never ingested). Reference answers are computed from the raw PokeAPI JSON, never from the system's own output.
- **Evaluation** (`eval/run_eval.py`): runs every question through the real pipeline and scores it two ways. Deterministic checks: keyword accuracy, retrieval hit@k, decline accuracy, false-decline rate, latency and cost. RAGAS checks: faithfulness, context recall, factual correctness.
- **CI quality gate** (`.github/workflows/eval.yml`): on PRs that touch `src/`, `prompts/` or `eval/`, runs the eval and fails the build if any metric drops below its floor in `eval/gate.json`. It builds the real index, caches it, and posts the numbers to the run summary.
- **Langfuse tracing** (optional): one trace per question with nested `hybrid_retrieval` (which retriever found each chunk), `rerank` (scores) and `generation` (prompt, tokens) steps. It turns on when the `LANGFUSE_*` keys are set.
- **Metrics dashboard:** every request logs latency, tokens, cost and decline/error status to `data/metrics/qa_metrics.jsonl`. The Streamlit "📊 Metrics" panel shows p50/p95 latency, cost per request, citation coverage and failure rate.
- **Corpus expansion:** evolution chains, notable moves (ranked by power), type matchups, egg groups, habitat and generation.

## Phase 2 (completed): Production RAG

- Corpus covers Pokémon identity, Pokédex flavor text (one document per game version), types, abilities, base stats, height, and weight — pulled from PokeAPI's `/pokemon` and `/pokemon-species` endpoints
- Hybrid retrieval: BM25 keyword search + ChromaDB vector search, combined via reciprocal rank fusion (`EnsembleRetriever`)
- Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) narrows the combined candidates down to the most relevant chunks before generation
- Citation enforcement: if every reranked chunk scores below a confidence threshold, the app returns "I don't have enough information to answer that." without calling the LLM at all; the prompt also instructs the model to decline with the same exact wording when the context it's given doesn't support a confident answer
- Versioned prompts (`prompts/qa_prompt_v*.txt` + `prompts/CHANGELOG.md`) so prompt changes are tracked and reversible
- Simple Streamlit UI for asking questions, with the hybrid retriever and reranker model built once and cached rather than rebuilt per question

See `docs/phase2-decisions.md` for why hybrid retrieval, why this reranker model, and how the confidence threshold was chosen.

## Phase 1: Basic RAG

- Fetches Pokémon and Pokédex (species) data from [PokeAPI](https://pokeapi.co) — no API key needed
- Chunks the text (~600 tokens, 100 token overlap) and embeds it with OpenAI embeddings
- Stores embeddings in a local ChromaDB vector store
- Retrieves the top-k relevant chunks for a question and generates an answer with citations using LangChain

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your OpenAI API key (PokeAPI needs no key; the `LANGFUSE_*` keys are optional):
   ```bash
   cp .env.example .env
   ```
3. Build the vector index (fetches Pokémon data, chunks it, embeds it; ~1 minute):
   ```bash
   python -m src.ingestion.run_ingestion
   ```
4. Launch the app:
   ```bash
   streamlit run app.py
   ```
   The first question triggers a one-time download (~90MB) of the cross-encoder reranker model from Hugging Face.

## Running tests

```bash
pytest tests -v
```

All tests mock PokeAPI, OpenAI, and the reranker model, so they run without real API keys, network access, or model downloads.

## Running the evaluation

Needs a real `OPENAI_API_KEY` and a built index (setup step 3).

```bash
python -m eval.run_eval                         # full run with RAGAS scoring (~9 min)
python -m eval.run_eval --no-ragas --limit 10   # quick check, no judge calls
python -m eval.run_eval --gate eval/gate.json   # exit 1 if a metric is below its floor
python -m eval.build_golden_dataset             # regenerate the golden set from data/raw
```

Results are written to `eval/results/run_<timestamp>.json` (every answer, retrieved chunk and score) and `eval/results/latest.json`. To enable the CI gate on GitHub, add an `OPENAI_API_KEY` repository secret. Without it, `eval.yml` skips with a warning.

## Project layout

- `src/ingestion/` — PokeAPI client, document building, chunking, and the ingestion pipeline
- `src/retrieval/` — vector store, hybrid (BM25 + vector) retriever, and cross-encoder reranker
- `src/generation/` — the question-answering chain (retrieve → rerank → citation-enforcement gate → generate)
- `src/observability/` — Langfuse tracing and the local metrics log
- `eval/` — golden dataset, its builder, scoring, the eval runner, gate floors, and committed results
- `prompts/` — versioned prompt templates + changelog
- `data/raw/` — cached raw PokeAPI responses (gitignored, not committed)
- `chroma_db/` — local vector store index (gitignored, regenerated by ingestion)
- `docs/` — architecture and design decision records

## Roadmap

- Harder eval categories: multi-hop questions ("which of Bulbasaur's evolutions is heaviest?") and paraphrased questions that don't match the corpus's wording
- Model dual-type matchups (immunities, 4× weaknesses) instead of per-type sentences
- Meter RAGAS judge cost alongside generation cost
