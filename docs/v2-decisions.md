# ComicOracle v2 — retrieval ablation + agentic RAG

Phase 3 built an evaluation harness and a CI quality gate. v2 uses that harness to answer
two questions about the system I had already built:

1. **Did each retrieval stage earn its place?** Phase 2 stacked BM25 on top of vector
   search, then a cross-encoder reranker on top of that, because each one *should* help.
   v2 measures each stage on its own (vector only, BM25 only, hybrid, hybrid + rerank).
2. **What can't single-shot RAG answer, and does an agent fix it?** Retrieving 5 chunks
   and generating once can't answer "which Generation I Fire-types have Speed above 90?":
   the answer is spread across every Fire-type's document. v2 adds a hard question set that
   targets this, and an opt-in agent that can choose between text search and exact queries
   over a stats table.

Everything below is measured with the Phase 3 harness: same RAGAS judge (gpt-4o-mini),
same deterministic metrics, real API calls. No result file was edited; every table is
generated from `eval/results/` by `eval/v2_report.py`.

## What was built

| Piece | Where | What it does |
|---|---|---|
| Hard question set | `eval/build_hard_dataset.py` → `eval/golden_hard.json` | 28 questions: 6 filter, 6 superlative, 6 multi-hop, 6 paraphrase, 4 unanswerable. References come from the raw PokeAPI cache, never from the system under test. |
| Retrieval modes | `src/retrieval/modes.py`, `--retrieval-mode` | `vector`, `bm25`, `hybrid`, `hybrid_rerank`. Without the reranker there are no scores, so the confidence gate is off for the first three. |
| Stats table | `src/agent/stats_table.py` | One row per Pokémon (types, generation, six stats, height, weight, habitat, egg groups, evolution family), formatted `"<name>: …"` so a row counts as a retrieved context. |
| Tools | `src/agent/tools.py` | `search_pokedex` (hybrid + rerank, scored against the user's own question) and `query_stats` (validated filter / sort / limit; errors go back to the model, not up the stack). |
| Agent loop | `src/agent/agent.py` | gpt-4o-mini with both tools bound, at most 5 model calls, a code guard that declines when no tool returned data. |
| Eval + CI | `--pipeline agent`, `eval/gate_agent_hard.json`, `eval.yml` | The agent must clear the Phase 3 floors on the golden set and its own floors on the hard set. |
| App | `app.py` sidebar toggle | "Agent mode (v2)", off by default, with a "Tools used: …" caption. |

## Results

<!-- BEGIN GENERATED: python -m eval.v2_report --write docs/v2-decisions.md -->
Generated from `eval/results/` by `python -m eval.v2_report`. Where a configuration ran more than once, cells show the mean and (min–max).

### Retrieval ablation (classic pipeline)

**Golden set (88, Phase 3)**

| retrieval | faithfulness | factual corr. | keyword acc. | hit@5 | decline acc. | p50 latency |
|---|---|---|---|---|---|---|
| vector | 0.987 | 0.929 | 97.4% | 100.0% | 100.0% | 1340 ms |
| bm25 | 0.833 | 0.013 | 1.3% | 11.5% | 100.0% | 952 ms |
| hybrid | 0.975 | 0.894 | 94.9% | 98.7% | 100.0% | 1423 ms |
| hybrid_rerank | 0.991 | 0.924 | 97.4% | 100.0% | 100.0% | 1459 ms |

**Hard set (28, v2)**

| retrieval | faithfulness | factual corr. | keyword acc. | hit@5 | decline acc. | p50 latency |
|---|---|---|---|---|---|---|
| vector | 0.871 | 0.402 | 29.2% | 41.7% | 100.0% | 1294 ms |
| bm25 | 0.833 | 0.042 | 0.0% | 4.2% | 100.0% | 896 ms |
| hybrid | 0.827 | 0.381 | 29.2% | 37.5% | 100.0% | 1323 ms |
| hybrid_rerank | 0.774 | 0.323 | 20.8% | 29.2% | 100.0% | 1426 ms |

### Classic vs agent

**Golden set (88, Phase 3)**

| pipeline | runs | faithfulness | factual corr. | keyword acc. | hit@5 | decline acc. | p50 latency | cost / question | avg tool calls |
|---|---|---|---|---|---|---|---|---|---|
| classic (hybrid + rerank) | 1 | 0.991 | 0.924 | 97.4% | 100.0% | 100.0% | 1459 ms | $0.000117 | – |
| agent, agent_v1 (superseded) | 1 | 0.982 | 0.916 | 98.7% | 100.0% | 80.0% | 2904 ms | $0.000331 | 1.34 |
| agent, agent_v2 (superseded) | 2 | 0.987 (0.983–0.990) | 0.934 (0.932–0.935) | 100.0% | 100.0% | 85.0% (80.0–90.0) | 2535 ms (2421–2649) | $0.000350 (0.000347–0.000354) | 1.18 (1.17–1.19) |
| agent, shipped (gather, then strict answer) | 2 | 0.986 (0.981–0.991) | 0.902 (0.900–0.904) | 96.8% (96.2–97.4) | 100.0% | 90.0% | 3432 ms (3293–3571) | $0.000439 (0.000435–0.000442) | 1.18 (1.17–1.18) |

**Hard set (28, v2)**

| pipeline | runs | faithfulness | factual corr. | keyword acc. | hit@5 | decline acc. | p50 latency | cost / question | avg tool calls |
|---|---|---|---|---|---|---|---|---|---|
| classic (hybrid + rerank) | 1 | 0.774 | 0.323 | 20.8% | 29.2% | 100.0% | 1426 ms | $0.000146 | – |
| agent, agent_v1 (superseded) | 1 | 0.795 | 0.780 | 91.7% | 87.5% | 75.0% | 2774 ms | $0.000294 | 1.04 |
| agent, agent_v2 (superseded) | 2 | 0.777 (0.772–0.783) | 0.782 (0.780–0.785) | 89.6% (87.5–91.7) | 83.3% | 100.0% | 2369 ms (2283–2454) | $0.000312 (0.000311–0.000313) | 0.89 |
| agent, shipped (gather, then strict answer) | 2 | 0.829 (0.818–0.839) | 0.803 (0.780–0.827) | 85.4% (83.3–87.5) | 91.7% (87.5–95.8) | 100.0% | 3679 ms (3512–3845) | $0.000385 (0.000383–0.000386) | 0.96 (0.93–1.00) |

### Hard set by category

| category | n | classic keyword acc. | agent keyword acc. | classic factual corr. | agent factual corr. |
|---|---|---|---|---|---|
| filter | 6 | 0.0% | 83.3% | 0.258 | 0.947 (0.935–0.958) |
| superlative | 6 | 33.3% | 100.0% | 0.382 | 1.000 |
| multi_hop | 6 | 0.0% | 91.7% (83.3–100.0) | 0.207 | 0.655 (0.572–0.738) |
| paraphrase | 6 | 50.0% | 66.7% | 0.445 | 0.612 |
| unanswerable (decline acc.) | 4 | 100.0% | 100.0% | – | – |
<!-- END GENERATED -->

## Findings

### 1. Retrieval ablation: on the original 88 questions, vector search alone ties the full pipeline

Vector-only and hybrid + rerank both score 97.4% keyword accuracy and 100% hit@5. Hybrid
without the reranker is slightly lower: it lost 2 questions and wrongly declined 2 answerable ones.
BM25 alone is unusable here: it declined 97.4% of answerable questions, and its context recall was 0.05.
These are one-run, 2-question differences, inside the run-to-run noise measured in Phase 3,
so the defensible claim is **"BM25 adds nothing measurable on this data"**, not "BM25 hurts".
The reranker does earn one thing regardless: it's the only stage that produces relevance
scores, which the "decline when nothing relevant" gate needs.

My reading of why BM25 fails: Pokédex text repeats the same words ("Pokémon", "type",
"base") in almost every chunk, so keyword scores barely separate the right chunk from the wrong one.
The case where BM25 should earn its place, exact rare strings such as move and ability names,
isn't what this golden set mostly asks. A fair follow-up test would key questions on those.

### 2. The hard set breaks single-shot RAG, whatever the retrieval

On the hard set every classic configuration scores 0% on filter questions, and the best
gets 29.2% keyword accuracy. The answer to "which Gen I Fire-types have Speed above 90?" is
spread across five Pokémon, and retrieval hands the generator five chunks. In the
production run those were Moltres, Ponyta, Flareon, Rapidash and Typhlosion, so the model
answered "only Rapidash", reasoning correctly over incomplete evidence.

Two consequences matter beyond this project:
- **Faithful isn't correct.** "Highest HP among Gen I Normal-types": classic said Snorlax
  (160), citing the Snorlax chunk. The answer is Chansey (250), which wasn't retrieved. RAGAS
  scored it faithfulness 1.0, factual correctness 0.0.
- **Relevance isn't completeness.** The reranker's top scores on these questions were 2.7 to 5.6,
  far above the 0.0 gate. The chunks *were* relevant, just not complete. The confidence gate
  can't see that.

On the hard set, adding the reranker lowered hit@5 (37.5% → 29.2%). My reading: for
"which X have Y" questions, the chunks that best match the wording are ones that *talk about*
fire and speed, not the Pokémon whose stats match.

### 3. The agent fixes the question types it was built for

Hard set, shipped agent vs classic, keyword accuracy: **filter 0% → 83%, superlative 33% →
100%, multi-step 0% → 92%,** reworded 50% → 67%. Overall it goes from 20.8% to 85.4%, and factual
correctness from 0.32 to 0.80. It usually needs one tool call (`query_stats` with
type, generation and a stat threshold). It declined all 4 unanswerable hard-set questions in both runs.

### 4. Agents fail differently, and the decline floor caught it

Agent prompt v1 matched classic on every golden metric except decline accuracy (8/10
against a 0.9 floor). Asked who is similar to Pikachu, it **invented its own similarity
criteria** and ran a stats query with them. Asked Pikachu's favorite food, it presented a
Pokédex line about roasting berries as the answer. The code guard ("no tool returned data →
decline") couldn't help, because the tools did return data. Classic RAG's failure mode is
missing evidence. The agent's is **making an unanswerable question look answerable.**

Two revisions were allowed by the design before reporting a miss:
- **Prompt v2:** general rules (answer only what the results state, don't invent
  criteria), the data's coverage (Pokémon #1–#200), and search with the property asked
  about. It held the hard-set gains and fixed the hard-set decline miss, but the golden
  decline floor **passed in one run and failed in the other** on the same two questions.
- **Revision 2, shipped: gather, then answer.** The agent only gathers evidence. A separate
  call with the classic strict QA prompt writes the answer from it, and sees each tool's
  query and match count. It **passes the golden gate in both runs** (9/10 declines each). It
  fixed "who is similar"; "favorite food" is still answered in every run, so the
  design's 10/10 decline target is missed (see Limitations).

### 5. What the shipped agent costs

| | golden keyword acc. | golden decline | hard keyword acc. | p50 | cost / question |
|---|---|---|---|---|---|
| prompt v2 (superseded) | 100% | 85% (90 / 80) | 89.6% | 2.5 s | $0.00035 |
| gather + strict answer (shipped) | 96.8% | 90% (both runs) | 85.4% | 3.4–3.7 s | $0.00044 golden / $0.00039 hard |
| classic | 97.4% | 100% | 20.8% | 1.5 s | $0.00012 |

The strict answer call buys a reliable pass on the decline floor, at about 4 points of
keyword accuracy, about 25% more cost and about 1 s of latency compared with prompt v2. Agent prompt
v1's token breakdown shows where agent cost comes from: about 900 tokens of instructions
(system prompt plus tool definitions) resent on every call, about 90% of its input. The shipped
version adds one more call. In absolute terms it's still about 2,300 questions per dollar.

## Limitations (stated, not hidden)

- **The design's main anti-goal is not met.** The v2 design says the agent's decline
  accuracy on the original 10 unanswerable questions "must stay at 10/10", and counts anything
  less as a failure even if everything else works. The shipped agent scores **9/10 in both
  runs**, because it answers "What is Pikachu's favorite food?" every time (cause below). It
  clears the CI floor (0.9) but misses that stricter target. Agent mode is opt-in and off by
  default. The classic pipeline, which the app uses unless you switch, declines 10/10.
- **The prompt was tuned on the test questions.** Prompt v2's rule that the data covers
  only #1–#200 was added after v1 failed hard question h027. Its "don't invent criteria"
  rule was added after golden questions q082/q083. The wording avoids the eval's phrasing,
  but the *rules* came from those failures, and the shipped configuration was chosen on the
  same questions. So the decline numbers (9/10 golden, 4/4 hard) come from questions that
  shaped the prompt; they are not a held-out result. 7 of the 8 hard-set declines (two runs) used zero
  tool calls, which is that prompt text at work.
  **Held-out check, run afterwards:** 10 new unanswerable questions
  (`eval/golden_unanswerable_fresh.json`), committed before any run. They cover attributes the
  data lacks about Pokémon in the corpus (favorite season, birthday, friends, popularity),
  Pokémon outside #1–#200, and real-world facts. The shipped agent declined **10/10** in one
  run, $0.0039 in total. Unlike the hard set, 7 of the 10 declines came *after* tool calls
  that found nothing relevant, so the decline didn't just come from the prompt. It's one
  run of 10 questions: evidence that the favorite-food miss isn't a broad pattern, not proof.
  The Gardevoir question used all 5 model calls before declining ($0.0014, 3.6× the average).
- **One run per classic configuration, two per agent configuration.** Several
  differences are one or two questions, and Phase 3 measured up to 8 questions moving by more than
  0.2 on judge scores between identical runs.
- **The golden decline floor sits exactly at 0.9 for the shipped agent.** The category has 10
  questions, so one answer is 10 points. The CI agent step can flake on a single question.
  The floor stays where it is; the honest fixes are more unanswerable test questions, or a
  better system.
- **"Pikachu's favorite food" is never declined by the agent.** Its targeted search finds a
  line about Pikachu roasting berries, and gpt-4o-mini reads "eats" as "favorite". Classic's
  retrieval never shows it that line. (I first guessed the cause was the agent's long
  conversation diluting the strict rule. A smoke test disproved that: the strict prompt
  alone makes the same mistake on the agent's evidence.)
- **The answer step can drop rows the tool returned.** For h001, `query_stats` returned exactly
  the 5 right Pokémon with "5 Pokémon matched; all 5 are listed", and the strict answer call
  wrote out 3 in both runs. Exact data doesn't help if the model copies it imperfectly. A
  next step would be to render complete match lists in code, not through the model.
- **The relevance safeguard blocks a legitimate rephrase.** `search_pokedex` reranks against
  the user's original question so the agent can't rephrase past the gate. For "What's
  Pikachu's kryptonite?" the agent searched correctly ("Pikachu weakness"), but the
  cross-encoder doesn't know kryptonite means weakness, so it declined in every run.
- **A prompt example leaked one hard question.** The first `query_stats` example ("Fire-types
  with Speed above 90") matched hard question h001 almost word for word. It was
  replaced before prompt v2. The prompt v1 numbers are kept and labeled, and the shipped
  results are clean.
- **Evaluated on gpt-4o-mini only** (generator and judge), on a 200-Pokémon corpus.
- **Where the token breakdown comes from.** The agent's per-call token figures (about 1,980
  input tokens, about 90% of it instructions) come from prompt v1's metrics log, which the eval
  runner folded into a summary and then deleted. Result files written after the final review
  keep each question's tokens, cost and latency, so later figures can be traced to a file.
- **The classic ablation runs were recorded at several commits** (work kept being
  committed while the 8 runs executed). None of those commits touched the classic
  retrieval or generation path.

## Gates

- `eval/gate.json` (unchanged from Phase 3) now gates **both** pipelines on the golden set:
  the agent must not regress what classic already does.
- `eval/gate_agent_hard.json`: floors a few points under the shipped agent's lower hard-set
  run (keyword 0.75, faithfulness 0.75, factual correctness 0.70, context recall 0.85, hit@5
  0.80, decline 0.75). Decline is 0.75 because the category has 4 questions and one miss is 25
  points. Every classic configuration fails this gate; every agent run passes it.
- Floors were never lowered to make a run pass. Two prompt revisions were the limit; the
  shipped configuration is the one that passed both golden runs.

## How to explain this in an interview

**The 30-second version.** "I built a RAG system over Pokédex data with hybrid retrieval, a
reranker, a confidence gate and a CI eval gate. Then I came back to it and used my own eval
harness to question my earlier decisions. First, an ablation: on my original questions,
plain vector search tied my full hybrid + rerank pipeline. Second, I wrote a harder question
set (filters, 'highest', multi-step), and the pipeline scored 0% on filters, because the
answer is spread across many documents and retrieval hands over five. So I added an agent
with two tools: the existing search, and an exact query over a stats table. Hard-set
accuracy went from 21% to 85%, with the original questions still passing the same quality gate."

**If they ask "why not just use an agent everywhere?"** Cost and risk. It's about 3.7× the
cost per question and about 2.4× the latency. Its new failure mode is inventing criteria to answer
questions the data can't. It ships as an opt-in mode, and classic stays the default.

**If they ask about evaluation.** Reference answers come from the raw API data, never
from the system. Faithfulness alone is misleading (the Snorlax example: 1.0 faithful, 0.0
correct), so it's paired with factual correctness and deterministic checks. The decline
floor caught the agent's failure before it shipped. I disclosed my own eval leak and the
hypothesis I got wrong.

**If they ask what's next.** Render complete stat-query results in code instead of trusting
the model to copy them. Grow the unanswerable set so one question isn't 10 points. Let
`search_pokedex` rerank against both the user's question and the agent's query, so
legitimate rephrases aren't blocked. Test BM25 on exact move and ability names, where it
should actually matter.
