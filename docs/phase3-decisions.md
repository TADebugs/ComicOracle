# Phase 3 design decisions

Records the *why* behind Phase 3's observability and evaluation work. Same format as
`docs/phase2-decisions.md`: decision, evidence, trade-off. Every number below comes from
a script run whose output is committed under `eval/results/`.

## Why Langfuse for tracing

A RAG answer is the end of a four-stage pipeline (hybrid retrieval → rerank → confidence
gate → generation). When an answer is wrong, the first question is *which stage* went
wrong: did retrieval miss the chunk, did the reranker bury it, or did the LLM ignore it?
Langfuse records one trace per question with a nested observation per stage:

- `hybrid_retrieval`: every candidate, labelled with which sub-retriever found it
  (`vector`, `bm25`, `both`), so the value of hybrid search is visible per query
- `rerank`: the cross-encoder score of each kept chunk (the number the confidence gate uses)
- `generation`: the exact prompt sent and its token usage

Verified live on 2026-12-22: a real question produced one trace with all four nested
observations, the question/answer, per-chunk retriever labels, rerank scores, the exact
prompt, and token usage. The generation observation is tagged with the model, so Langfuse
prices it itself. Its $0.000084 for 500 input + 15 output tokens matches the app's own
`compute_cost_usd` exactly, an independent check of the cost metric.

It is open source (self-hostable), has a free cloud tier, and its Python SDK wraps
OpenTelemetry, so there's no proprietary agent. Tracing is **best-effort by design**: it's
disabled when the `LANGFUSE_*` keys are unset, and any tracing exception is logged and
swallowed, because observability must never take down the thing it observes.

## Why a local metrics log as well

Langfuse answers "what happened on this request". The local JSONL log
(`data/metrics/qa_metrics.jsonl`, shown in the Streamlit "📊 Metrics" expander) answers
"how is the system doing overall" with no external service: p50/p95 latency, average cost
per request, citation coverage (% answered vs declined), and failure rate. The policy is
the opposite of tracing: a pipeline error is recorded **and re-raised**, because metrics
must never hide a real failure.

Measured on the real app (6 questions, including 2 deliberate out-of-corpus ones):
p50 1.8 s, p95 3.5 s, ~$0.0001 per answered question on gpt-4o-mini, citation coverage
66.7% (the 2 declines). The first request is slower because it pays BM25 index and
reranker warm-up.

## How the golden dataset was built

`eval/golden_dataset.json`: 88 questions in 11 categories, generated
by `eval/build_golden_dataset.py`.

- **Ground truth comes from PokeAPI, never from the system under test.** Reference answers
  are computed from the raw API JSON cached by ingestion (`data/raw/`). Asking the RAG
  system and saving its answers would make the eval measure agreement with itself.
- **Seeded sampling** (seed 42, 8 Pokémon per category, hyphenated names skipped) makes the
  dataset reproducible from the same raw data.
- **Categories mirror the corpus:** type, stats, abilities, height/weight, evolution,
  moves, type matchups, habitat/egg group/generation, plus:
  - **comparison** (8): "Which is heavier, Bayleef or Wooper, and how much does each
    weigh?" needs facts from *two* Pokémon profiles, so retrieving one is not enough.
  - **flavor_text** (6): hand-written from the actual Pokédex entries (each checked against
    the ingested text).
  - **unanswerable** (10): off-topic questions, questions about real Pokémon that are
    *not ingested* (Garchomp, Lucario, Riolu: the LLM knows these from pretraining and
    must still decline), and Pokémon questions the corpus has no data for ("Who voices
    Pikachu in the anime?").

**Fixed on the first run:** the first full run flagged two correct flavor-text answers as
misses because the keyword was "sing"/"eat" while the answers said "singing"/"eating"
(keywords match whole words, so "85" doesn't match "185"). The keywords were changed; the
answers were not. The same run showed context recall 1.000 and hit@k 100%: single-fact
questions phrased like the corpus's own sentences are too easy, which is why the
comparison category was added before the final run.

## Which metrics, and why

| Layer | Metric | Question it answers |
|---|---|---|
| Deterministic | keyword accuracy | Does the answer contain the key facts (whole-word match)? |
| Deterministic | retrieval hit@5 | Did the 5 chunks given to the LLM include the target Pokémon's chunk(s)? |
| Deterministic | decline accuracy | On unanswerable questions, did it decline? (citation enforcement) |
| Deterministic | false-decline rate | On answerable questions, did it wrongly decline? |
| RAGAS (LLM judge) | faithfulness | Are the answer's claims supported by the retrieved chunks? (hallucination) |
| RAGAS (LLM judge) | context recall | Do the retrieved chunks contain the facts in the reference? (retrieval) |
| RAGAS (LLM judge) | factual correctness (F1) | Does the answer match the reference? (end-to-end) |

Scoring rules: unanswerable rows are never sent to the judge (there are no claims to
check). An answerable question that was wrongly declined scores factual correctness 0 and
has no faithfulness score, so declining can't inflate faithfulness.

RAGAS 0.4.4's `metrics.collections` API was checked against the installed package and with
a live smoke test before writing code: an answer with one planted false claim ("It is also
a Fire type") scored faithfulness 0.5, as expected.

## Results

Final dataset (88 items), two full runs on the same commit
(`eval/results/run_20261222T221729Z.json`, `eval/results/run_20261222T222611Z.json`). Generator and
judge: gpt-4o-mini. One run takes ~9 minutes. Generation costs ≈ $0.009 per run (metered
from token usage); the RAGAS judge calls are not metered by the script, so check the OpenAI
usage page for those.

| Metric | Run 1 | Run 2 |
|---|---|---|
| Faithfulness (RAGAS) | 0.983 | 0.989 |
| Context recall (RAGAS) | 1.000 | 1.000 |
| Factual correctness, F1 (RAGAS) | 0.921 | 0.936 |
| Keyword accuracy | 100.0% | 98.7% |
| Retrieval hit@5 | 100.0% | 100.0% |
| Decline accuracy (10 unanswerable) | 100.0% | 100.0% |
| False-decline rate (78 answerable) | 0.0% | 0.0% |
| p50 / p95 latency | 1525 / 2207 ms | 1507 / 2041 ms |
| Avg generation cost per answered question | $0.000116 | $0.000116 |

Per category (unanswerable omitted: 10/10 declined in both runs):

| Category | n | Factual correctness (run 1 / run 2) | Faithfulness (run 1 / run 2) |
|---|---|---|---|
| type | 8 | 1.000 / 1.000 | 1.000 / 1.000 |
| stats | 8 | 1.000 / 1.000 | 1.000 / 1.000 |
| abilities | 8 | 1.000 / 1.000 | 1.000 / 1.000 |
| physical | 8 | 1.000 / 1.000 | 1.000 / 1.000 |
| evolution | 8 | 0.975 / 0.975 | 1.000 / 1.000 |
| moves | 8 | 0.709 / 0.775 | 1.000 / 1.000 |
| matchup | 8 | 0.755 / 0.858 | 0.831 / 0.892 |
| habitat_egg_generation | 8 | 1.000 / 1.000 | 1.000 / 1.000 |
| comparison | 8 | 1.000 / 1.000 | 1.000 / 1.000 |
| flavor_text | 6 | 0.723 / 0.695 | 1.000 / 1.000 |

What the numbers say:

- **Citation enforcement works in two layers.** All 10 unanswerable questions were declined
  in both runs. The reranker confidence gate stopped 7 of them
  before any LLM call (off-topic questions score about −11; Garchomp and Riolu about −5 to −7;
  Lucario only −0.4, just under the 0.0 threshold). The other
  3 ("Who is similar to Pikachu?", "What is Pikachu's favorite food?", "Who
  voices Pikachu in the anime?") are about an ingested Pokémon, so they cleared the gate
  (scores 2.1, 4.3, 1.5) and were declined by
  the prompt's decline instruction. Neither layer alone would have caught all 10.
- **No hallucinated Pokémon facts.** Faithfulness is 1.000 in every category except type
  matchups (0.83–0.89). There the model sometimes adds reasoning the chunk doesn't state
  ("because it is a Normal-type"), and the corpus's per-type matchup sentences invite that.
- **Retrieval is not the bottleneck on this set.** Context recall 1.000 and hit@5 100%,
  including the two-document comparison questions. The remaining errors are in generation
  (listing 3 of 6 moves, dropping one of three weaknesses) and in judge noise.
- **Single-question judge scores are noisy; aggregates are stable.** The same correct
  moves answer scored factual correctness 1.0 in one run and 0.0 in the other; 8 questions
  swung by more than 0.2. The aggregate moved 1.5 points. Lists (moves, matchups) and
  free-text Pokédex answers have the lowest and noisiest factual-correctness scores,
  because the judge splits them into many small claims.

## How the CI gate floors were chosen

`eval/gate.json` holds one floor per metric. `run_eval.py --gate` fails the build if any
aggregate falls below its floor, or if a metric is missing (so a broken run can't pass).

| Metric | Floor | Lowest measured |
|---|---|---|
| faithfulness | 0.95 | 0.983 |
| context_recall | 0.95 | 1.000 |
| factual_correctness | 0.85 | 0.921 |
| keyword_accuracy | 0.93 | 0.987 |
| retrieval_hit_rate | 0.95 | 1.000 |
| decline_accuracy | 0.90 | 1.000 |

Each floor sits a few points under the lower of the two runs. That leaves room for the
observed run-to-run noise (~1.5 points on the judged metrics, one keyword miss) while still
catching a real regression: losing 6 of 78 keyword answers, letting 2 of 10 unanswerable
questions through, or faithfulness falling below 0.95 all fail the build. The floors gate
aggregates only, never single questions, because single-question judge scores swing too
much to gate on. All three real runs (including the 80-item first run) pass, and a
synthetic degraded summary fails with one message per metric. Floors should be raised as
the dataset gets harder, not lowered to make a PR pass.

## Cost and scope trade-offs

- **Full corpus in CI, not a reduced one.** The plan suggested a small eval-only corpus to
  keep CI cheap. Measured, full ingestion takes ~60 s for 4,200 short chunks
  (embedding cost is a fraction of a cent at text-embedding-3-small pricing; estimated, not
  metered), and a small corpus would make retrieval artificially easy. `eval.yml`
  builds the real 200-Pokémon index and caches it, keyed on the ingestion code's hash, so
  PRs that don't touch ingestion make zero PokeAPI calls.
- **Separate workflow.** `ci.yml` stays fast, free and fully mocked. `eval.yml` only runs
  on PRs touching `src/`, `prompts/` or `eval/`, and skips with a warning when the
  `OPENAI_API_KEY` secret isn't available (for example on fork PRs).
- **Judge = generator model (gpt-4o-mini).** A stronger judge such as gpt-4o has a ~16× higher
  per-token price. The trade-off is possible self-preference bias and judge noise (one
  word-for-word correct moves answer got factual correctness 0.0). It is reported, not
  hidden, and is part of why the gate floors have a margin.

## Known limitations

- **Type matchups are per-type, not combined.** The corpus states each type's weaknesses
  separately ("As a Grass-type… As a Flying-type…"), so dual-type immunities and 4×
  weaknesses aren't modelled. The golden set mirrors the corpus, so this is measured as
  "does it report the corpus faithfully", not "is it right about game mechanics".
- **Generation uses the model's default temperature**, so answers vary slightly between
  runs. That is the product as it ships; the gate tolerates it through its margins.
- **Single-fact lookups dominate the set.** Multi-hop questions ("which of Bulbasaur's
  evolutions is heaviest?") are the next category to add.
