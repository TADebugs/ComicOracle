# Phase 2 design decisions

Records the *why* behind Phase 2's production-RAG choices, not just the *what* (that's in
`docs/architecture.md`). Written after implementation, based on what was actually measured
during Tasks B–D.

## Why hybrid retrieval (BM25 + vector)

Our corpus is short, fact-dense sentences ("pikachu is an Electric-type Pokémon", "pikachu's
base stats are HP 35, Attack 55...") rather than long prose. That shape favors two different
kinds of queries:

- **Exact-term queries** ("Electric-type", "base stats") — BM25's term-frequency scoring is
  the natural fit; it doesn't care about embedding geometry, just literal word overlap.
- **Semantic/conceptual queries** ("who is similar to Pikachu", "which Pokémon are strong
  against fire types") — vector search can surface conceptually related chunks that don't
  share exact wording.

Neither alone covers both cases well. Task B's test suite proves this directly: a fake vector
retriever that *misses* the Electric-type document still gets it back into the final result
via BM25 (`test_hybrid_retriever_surfaces_exact_term_match_via_bm25`), and a case where BM25
has no term overlap still surfaces the right document via the vector side
(`test_hybrid_retriever_surfaces_vector_only_match_for_semantic_queries`).

On the real corpus, combined retrieval for "Electric-type" returned electrode, pikachu,
jolteon, electabuzz, and raichu — all genuinely Electric-type — in under a second including a
real embedding call.

**Combination method:** LangChain's `EnsembleRetriever`, which implements reciprocal rank
fusion, weighted 0.5/0.5 between vector and BM25. The 0.5/0.5 split is a neutral starting
point, not empirically tuned — we don't have a labeled eval set yet (that's Phase 3's RAGAS
work). If retrieval quality issues show up in practice, tuning these weights is the first
lever to pull.

**Cost noted, not chased:** importing `langchain_classic.retrievers.EnsembleRetriever` takes
~6.5 seconds, paid once per process (not per query, not per test). The full 43-test suite
after adding this still ran in ~9 seconds total, so we didn't consider it worth avoiding by
hand-rolling reciprocal rank fusion.

## Why this reranker model

`cross-encoder/ms-marco-MiniLM-L-6-v2`: a small (~90MB), well-established baseline
cross-encoder trained on MS MARCO passage ranking, distributed via Sentence Transformers.
Chosen over larger cross-encoders because:

- It runs on CPU at interactive speed (no GPU requirement, no added infra for a Streamlit demo
  app) — reranking 15 candidates takes well under a second in practice.
- It's the standard "first thing to reach for" reranker in the Sentence Transformers
  ecosystem, so it's well documented and unsurprising to anyone maintaining this later.

Model loading is lazy (`get_reranker_model` only imports `sentence_transformers` when
actually called) specifically so that unit tests, which always inject a mocked model, never
pay the torch/transformers import cost. That changed the reranker test file's runtime from
6.5s to 0.03s.

## How the confidence threshold was chosen

`RERANK_CONFIDENCE_THRESHOLD = 0.0` in `src/generation/qa_chain.py`.

This cross-encoder outputs unbounded real-valued relevance logits, not a [0, 1] probability —
so the threshold had to be picked empirically, not assumed. We ran the real reranker (real
model, real corpus, real hybrid retrieval) against a handful of representative queries and
recorded the top-5 scores:

| Query | Nature | Top-5 rerank scores |
|---|---|---|
| "What type is Pikachu?" | relevant, in-corpus | 7.19, 4.30, 4.07, 3.86, 3.77 |
| "What are Charizard's base stats?" | relevant, in-corpus | 8.18, 0.11, -0.18, -0.43, -0.56 |
| "Who is similar to Pikachu?" | in-corpus topic, unanswerable (no relation data) | 2.11, 2.11, 2.07, 1.93, 1.85 |
| "What is the capital of France?" | irrelevant, out-of-corpus | -10.98, -11.02, -11.04, -11.04, -11.05 |
| "Explain quantum computing." | irrelevant, out-of-corpus | -10.35, -10.37, -10.65, -11.08, -11.14 |

Clearly-relevant queries had at least one score well above 0; clearly-irrelevant queries had
every score below -10. `0.0` sits in the wide, empty gap between those two clusters, so
`answer_question` skips the LLM call only when **every** reranked chunk scores below it.

**Deliberately not caught by the threshold:** "Who is similar to Pikachu?" — every score is
positive (~2) because the retrieved chunks genuinely are about Pikachu, so the confidence
gate correctly lets it through to generation. The corpus just doesn't contain relation/
evolution data to answer the *similarity* question, and that's the prompt's job to catch
(`qa_prompt_v2.txt` instructs an exact decline phrase when context doesn't support a
confident answer) — confirmed live: the LLM responded "I don't know" for this query even
though it passed the confidence gate. This is intentional two-layer enforcement: the
threshold is a cheap, pre-generation filter for "nothing topically relevant retrieved"; the
prompt instruction is the fallback for "something topically relevant retrieved, but it still
doesn't answer the question."

**Status:** this is a first-pass threshold based on five manual queries, not a tuned value
from a labeled eval set. It's the right order of magnitude (there's a ~9-point gap between
the clusters above, so small drift in real usage is unlikely to cause misclassification), but
Phase 3's RAGAS golden dataset is the place to validate or adjust it against a larger, more
representative query set.
