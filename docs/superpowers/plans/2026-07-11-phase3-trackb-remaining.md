# Phase 3 Track B — Remaining Work (B2–B6)

> Context: written at ~5% context remaining in the session that built B1 (Langfuse
> tracing, done and pushed on `phase3-observability`, commit `00a1126`). This doc is
> the handoff for a fresh session to continue with the same TDD + checkpoint pattern
> used throughout: failing test → implement → pass → commit → real verification →
> checkpoint with user before the next task. Branch: `phase3-observability`.

## State as of this doc

- Track A (corpus expansion: evolution, moves, egg groups/habitat/generation, type
  matchups) — done, merged into this branch's history.
- Track B1 (Langfuse tracing) — done. `src/observability/tracing.py`,
  `describe_retrieval_contribution` in `hybrid_retriever.py`, `answer_question` takes
  optional `langfuse_client`. Verified live against a real Langfuse account — a real
  trace with all 4 nested observations (`answer_question`/`hybrid_retrieval`/`rerank`/
  `generation`) was confirmed via the Langfuse API, not just mocked tests.
- Track B2 (quality metrics dashboard) — **implemented, tests green, live Streamlit
  verification still pending** (see "B2 — resume point" below for exactly where this
  was paused).
- 119/119 tests passing, ruff clean, at last check (was 104 before B2's 15 new tests:
  11 in `tests/test_metrics.py`, 3 new + 1 updated field assertion for `metrics_log_path`
  across `test_qa_chain.py`/`test_config.py`).

### B2 — resume point (implementation done, verification not yet done)

Everything below was built TDD (failing test → implement → green) and is committed
on `phase3-observability`, but has **not yet** been checked with a real `streamlit run
app.py` session — that's the very next step for whoever picks this back up.

What's done:
- `src/observability/metrics.py` — `compute_cost_usd`, `record_qa_metrics`,
  `load_metrics`, `compute_summary`, exactly matching the design sketch originally in
  this doc (kept as-is, no deviations). 11 tests in `tests/test_metrics.py`.
- `src/config.py` — added `metrics_log_path: str = "data/metrics/qa_metrics.jsonl"` to
  `Settings`. `.gitignore` got a `data/metrics/` entry (same pattern as `data/raw/`).
  `.env.example` documents the optional `METRICS_LOG_PATH` override.
- `src/generation/qa_chain.py` — `answer_question` gained `metrics_log_path: Path |
  None = None` (defaults to module constant `DEFAULT_METRICS_LOG_PATH =
  Path("data/metrics/qa_metrics.jsonl")` when not passed — deliberately a plain
  constant, not a hidden `get_settings()` call, to keep the function's DI pattern
  consistent with the rest of the codebase; `app.py` is the one place that reads
  `Settings.metrics_log_path` and passes it in explicitly).
  - Retrieval + rerank + generation are wrapped in `try/except Exception`: on any
    exception, a metrics record with `error=True` is written and the exception is
    **re-raised** (metrics recording must never swallow a real failure — this is the
    opposite policy from tracing, which is intentionally best-effort/silent).
  - Low-confidence path records `declined=True, token_usage=None, cost_usd=None`.
  - Normal path records `declined=False`, real `token_usage` from
    `ai_message.usage_metadata`, and `cost_usd = compute_cost_usd(token_usage)`.
  - Latency measured via `time.perf_counter()` around the whole body.
- `app.py` — passes `metrics_log_path=Path(settings.metrics_log_path)` into
  `answer_question`, plus a new `st.expander("📊 Metrics")` section below the Q&A UI
  that loads `load_metrics()` + `compute_summary()` and renders 5 `st.metric()` tiles
  (total requests, p50/p95 latency, avg cost/request, citation coverage %), with a 6th
  failure-rate tile that only appears once `failure_rate_pct > 0`.
- Every pre-existing `answer_question(...)` call in `tests/test_qa_chain.py` was
  updated to pass an explicit `metrics_log_path=tmp_path / "metrics.jsonl"` — this
  was **necessary**, not cosmetic: without it, every test run would silently append
  real records to the actual repo's `data/metrics/qa_metrics.jsonl` (gitignored, but
  still filesystem pollution on every `pytest` run). Verified after the fix that no
  stray file appears under `data/` when running the suite (`git status --short data/`
  clean, `ls data/metrics` → not found).
- Full suite (119 tests) green, `ruff check src tests app.py` clean.

**What's NOT done yet for B2** — do this first before moving to B3:
1. Run `streamlit run app.py` for real, ask a few real questions (mix of answerable
   and a deliberately out-of-corpus one to trigger the decline path), and visually
   confirm the "📊 Metrics" expander shows sane numbers (non-zero latency, a real
   `avg cost/request` in the ballpark of a few thousandths of a cent for gpt-4o-mini,
   citation coverage reflecting the decline you triggered).
2. Confirm `data/metrics/qa_metrics.jsonl` actually gets created under the real repo
   root during that manual run (this is expected — it's the real, non-test default
   path — and is gitignored) and that its contents look right (`cat` it, or `python -c
   "from src.observability.metrics import load_metrics, compute_summary; from pathlib
   import Path; print(compute_summary(load_metrics(Path('data/metrics/qa_metrics.jsonl'))))"`).
3. Once verified: commit (already have an unpushed-but-uncommitted-nothing state to
   check — run `git status` first), push to `phase3-observability`, and report the
   verified numbers to the user as the B2 checkpoint before starting B3.

**Known gotcha to remember:** the working branch has been switched out from under the
agent 3+ times mid-session (by the user's IDE, not the agent). Always run
`git branch --show-current` before trusting file contents shown in context, and commit
frequently to minimize the window where uncommitted work could land on the wrong
branch (it hasn't been lost so far — git carries clean patches forward across
checkouts — but don't rely on that).

**Known gotcha with the Langfuse SDK (v4, OTel-based):** `get_trace_url()` /
`get_current_trace_id()` only work *inside* an active `start_as_current_observation`
`with` block — calling them after the block exits returns `None` and logs a "Context
error: No active span" warning. Not a bug, just SDK usage — don't rediscover this.

---

## Task B2: Quality metrics dashboard

**Goal:** track p50/p95 latency per request, cost-per-request, citation coverage (%
answered vs declined), and failure rate.

### Design

New file `src/observability/metrics.py`:

```python
import json
import time
from pathlib import Path
from statistics import median
from typing import Any

# Verify current pricing at platform.openai.com/pricing before trusting this —
# prices change. Values below are USD per token as of when this was written.
OPENAI_PRICING_PER_TOKEN = {
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
}


def compute_cost_usd(token_usage: dict[str, int] | None, model: str = "gpt-4o-mini") -> float | None:
    if not token_usage or model not in OPENAI_PRICING_PER_TOKEN:
        return None
    pricing = OPENAI_PRICING_PER_TOKEN[model]
    input_tokens = token_usage.get("input_tokens", 0)
    output_tokens = token_usage.get("output_tokens", 0)
    return input_tokens * pricing["input"] + output_tokens * pricing["output"]


def record_qa_metrics(
    path: Path,
    question: str,
    latency_ms: float,
    token_usage: dict[str, int] | None,
    cost_usd: float | None,
    declined: bool,
    error: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.time(),
        "question": question,
        "latency_ms": latency_ms,
        "token_usage": token_usage,
        "cost_usd": cost_usd,
        "declined": declined,
        "error": error,
    }
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def load_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(round(p * (len(sorted_values) - 1))))
    return sorted_values[index]


def compute_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "total_requests": 0, "p50_latency_ms": 0, "p95_latency_ms": 0,
            "avg_cost_usd": 0, "citation_coverage_pct": 0, "failure_rate_pct": 0,
        }
    latencies = sorted(r["latency_ms"] for r in records)
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]
    non_errors = [r for r in records if not r["error"]]
    answered = [r for r in non_errors if not r["declined"]]
    return {
        "total_requests": len(records),
        "p50_latency_ms": median(latencies),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "avg_cost_usd": (sum(costs) / len(costs)) if costs else 0,
        "citation_coverage_pct": (len(answered) / len(non_errors) * 100) if non_errors else 0,
        "failure_rate_pct": (sum(1 for r in records if r["error"]) / len(records)) * 100,
    }
```

**TDD order:** `compute_cost_usd` (mocked token dicts) → `record_qa_metrics`/`load_metrics`
(round-trip via `tmp_path`) → `compute_summary` (hand-built record lists covering: all
answered, mixed declined, mixed errors, empty list edge case).

### Wiring into qa_chain.py

`answer_question` needs to:
1. Wrap the whole body in `time.perf_counter()` timing.
2. On the low-confidence path: `declined=True`, `token_usage=None`, `cost_usd=None`.
3. On the normal path: `declined=False`, use the `token_usage` already computed for
   tracing (`ai_message.usage_metadata`), `cost_usd = compute_cost_usd(token_usage)`.
4. Wrap the actual retrieval/rerank/generation calls in `try/except` — on exception,
   record `error=True` and **re-raise** (metrics recording must never swallow a real
   user-facing error, unlike tracing which is allowed to no-op silently).
5. New param: `metrics_log_path: Path | None = None`. When `None`, don't record
   locally-injectable-for-tests default off; **or** default to always-on writing to
   `Path(get_settings().metrics_log_path)` — decide based on whether local JSONL
   logging is considered privacy-sensitive (it isn't, it's local only) — leaning
   towards **always record by default**, test-injectable path via `tmp_path`.
6. Add `metrics_log_path: str = "data/metrics/qa_metrics.jsonl"` to `Settings`, add
   `data/metrics/` to `.gitignore` (same pattern as `data/raw/`).

**Test the failure-rate path specifically:** inject an `llm` mock that raises, assert
`answer_question` still raises (doesn't swallow it) AND a metrics record with
`error=True` was written before the re-raise.

### Streamlit dashboard

Simplest: an `st.expander("📊 Metrics")` section in `app.py` (or a
`app_pages/metrics.py` page via `st.navigation` if the app grows a nav). Load via
`load_metrics()` + `compute_summary()`, render with `st.metric()` tiles for each of
the 4 numbers. No new endpoint/API needed — pure local file read. Manually verify by
asking a few questions through the running app, then confirming the dashboard
reflects them.

### Checkpoint after B2: commit, run full suite, push, report to user before B3.

---

## Task B3: Golden evaluation dataset

**Goal:** 50–100 manually verified Q&A pairs across all corpus dimensions built in
Track A, including intentionally-unanswerable questions.

### Format

`eval/golden_dataset.json` — list of:

```json
{
  "question": "What type is Pikachu?",
  "category": "type",
  "should_decline": false,
  "expected_keywords": ["Electric"]
}
```

Categories to cover (mirror Track A's dimensions, ~8-12 questions each to reach
50-100 total): `type`, `stats`, `abilities`, `flavor_text`, `evolution`, `moves`,
`matchup`, `habitat_egg_generation`, `unanswerable`.

`should_decline: true` questions are things genuinely outside the corpus — reuse the
exact ones already validated live earlier this session ("What is the capital of
France?", "Explain quantum computing.") plus corpus-adjacent-but-unanswerable ones
like "Who is similar to Pikachu?" (real Pokémon, but no relation data beyond
evolution — already confirmed this correctly declines).

`expected_keywords` is a loose sanity check (not exact match) — e.g. assert the
keyword appears in the answer, for a fast non-LLM smoke check before running the
heavier RAGAS pass.

### Starter set (expand to 50-100 following this pattern)

Already-verified-live examples from this session to seed the dataset:
- "What type is Pikachu?" → Electric-type — category: type
- "What is Bulbasaur weak to?" → Flying/Poison/Bug/Fire/Ice/Ground/Psychic — category: matchup
- "What does an Electric-type Pokemon beat?" → Flying/Water — category: matchup
- "What moves can Pikachu do?" → Thunder/Iron Tail/Thunderbolt/Wild Charge/Discharge/Slam — category: moves
- "What egg group is Pikachu in?" → Ground/Fairy — category: habitat_egg_generation
- "What generation is Bulbasaur from?" → Generation I — category: habitat_egg_generation
- "What does Pikachu evolve into?" → Raichu (thunder stone) — category: evolution
- "What is the capital of France?" → decline — category: unanswerable
- "Explain quantum computing." → decline — category: unanswerable
- "Who is similar to Pikachu?" → decline (no relation data) — category: unanswerable

Write a small Python script (or do it by hand) to generate the rest by sampling ~10
more Pokémon across the ingested 200 and asking one question per category — spot
check answers against the real running app before locking them into the dataset (the
"manually verified" part of the task name means a human/agent actually confirmed the
expected answer against a real run, not guessed).

### Checkpoint after B3: commit the dataset file, report count-per-category to user.

---

## Task B4: RAGAS evaluation script

**Goal:** offline faithfulness scoring (are claims in the answer supported by
retrieved chunks) against the golden dataset.

**⚠️ Verify the RAGAS API before writing code** — it has changed significantly across
versions historically. `pip install ragas`, then inspect the actual current API
(likely `ragas.metrics.Faithfulness`, `ragas.evaluate`, a `Dataset`/`EvaluationDataset`
wrapper, and an LLM+embeddings wrapper class) the same way this session verified
Langfuse's real API before coding against it — don't guess from possibly-stale
training knowledge.

### Design sketch (confirm exact API shape first)

`eval/run_ragas_eval.py`:
1. Load `eval/golden_dataset.json`.
2. For each question, call the real `answer_question(vector_store, question)` against
   the real ingested corpus, capturing `(question, answer, retrieved_contexts)` —
   `retrieved_contexts` needs the actual chunk texts used, so `answer_question` may
   need a way to return them (either extend its return dict with a `"contexts"` key,
   or call `retrieve`+`rerank` separately in the eval script mirroring its internals).
3. For `should_decline` questions: skip faithfulness scoring (no real claims to check
   support for), instead assert the answer equals `LOW_CONFIDENCE_ANSWER` — this is a
   citation-enforcement correctness check, not a faithfulness one. Track separately.
4. For answerable questions: feed `(question, answer, contexts)` triples to RAGAS's
   faithfulness metric, get a score per question.
5. Output: `eval/results/ragas_results_<timestamp>.json` with per-question scores +
   an aggregate mean faithfulness score + the decline-accuracy rate.
6. Print a summary table to stdout (pass/fail per question against some per-question
   threshold, plus the aggregate).

**Cost/scope note:** RAGAS faithfulness needs a real judge LLM call per question (not
mockable for a *real* eval run) — this script is meant to run against real
OPENAI_API_KEY, not in the fully-mocked CI pattern used elsewhere in this project.
Keep it as a manually-invoked script first; Task B5 decides how (if at all) it runs
in CI.

**Testability:** the parts that don't need a real LLM (dataset loading, the
decline-accuracy check, result aggregation math) should still get real unit tests
with fixtures, per the TDD pattern. The actual RAGAS scoring call itself is the one
piece that's inherently an integration test requiring real credentials — verify it
manually with real data (same as this session did for reranker download, Langfuse
tracing, etc.), don't try to mock RAGAS's internals.

### Checkpoint after B4: run once for real, share the faithfulness score + decline
accuracy with the user before deciding the CI gate threshold in B5.

---

## Task B5: CI regression gating

**Goal:** wire the RAGAS eval into GitHub Actions, fail the build if faithfulness (or
another key metric) drops below a threshold on PRs.

### Key constraint to flag to the user before implementing

Every other CI job in this project (`.github/workflows/ci.yml`) runs with **dummy**
`OPENAI_API_KEY=sk-test-key` and zero real API calls — that's an explicit constraint
that's held throughout Phase 1-3. A real RAGAS faithfulness eval **cannot** honor that
constraint — it needs a real judge LLM and real embeddings, meaning:
- A **real** `OPENAI_API_KEY` must be added as a GitHub Actions repository secret
  (this is a "modifying CI/CD pipeline" + "handling secrets" action — confirm with
  the user before touching repo secrets).
- Every PR run costs real (small) money and takes real time (embedding + judging ~50-
  100 questions).
- The corpus needs to exist for retrieval to work — running the full 200-Pokémon
  `run_ingestion` in CI is expensive; **recommend** a small scoped test corpus (just
  the ~20-30 Pokémon actually referenced in `golden_dataset.json`) built fresh each
  CI run instead, to keep CI fast and cheap. This needs a small helper (e.g.
  `eval/build_eval_corpus.py`) that ingests only those Pokémon.

### Design sketch

New workflow file `.github/workflows/eval.yml` (separate from `ci.yml` so a flaky/
costly eval run doesn't block the fast unit-test gate):
- Trigger: `pull_request` (maybe only on paths touching `src/`, `prompts/`, or
  `eval/golden_dataset.json`, to avoid running on doc-only PRs).
- Steps: checkout, setup python, install deps, build the scoped eval corpus, run
  `eval/run_ragas_eval.py`, parse the aggregate score, fail (`exit 1`) if below
  threshold.
- Threshold: **ask the user** what faithfulness floor they want (e.g. 0.7, 0.8) —
  don't invent one silently; this is a real quality bar decision. Document the
  chosen number and reasoning in Task B6's `phase3-decisions.md` (mirror how
  `RERANK_CONFIDENCE_THRESHOLD` was empirically justified in `phase2-decisions.md`).

### Checkpoint after B5: this one needs explicit user sign-off before pushing (repo
secret + a new cost-incurring CI workflow) — don't just merge it silently.

---

## Task B6: Documentation

- Update `docs/architecture.md`: add the observability layer to the pipeline diagram
  (tracing hooks after each stage, metrics recording, eval pipeline as a separate
  offline flow feeding CI).
- New `docs/phase3-decisions.md` (mirror `docs/phase2-decisions.md`'s structure —
  decision, evidence, why): why Langfuse (already have real justification from this
  session's "why do we use Langfuse" conversation — reuse it), how the golden dataset
  was constructed and verified, why the chosen faithfulness threshold, cost/scope
  tradeoffs made in B5 (scoped eval corpus vs full corpus).
- Update `README.md`: mention observability + eval in the feature list, note the
  `LANGFUSE_*` env vars are optional, mention `eval/run_ragas_eval.py` as a dev
  command.

### Checkpoint after B6: full regression suite + push + final Track B summary to user.

---

## General reminders for whoever picks this up

- Same pattern as every prior task this session: **failing test → implement → pass →
  commit → real verification against live data → checkpoint before next task.**
- Verify third-party SDK APIs (RAGAS especially) against the actually-installed
  version before writing code against remembered/guessed signatures — this session
  got burned by assumption-driven design zero times specifically *because* it always
  checked first (Langfuse, PokeAPI, Streamlit's AppTest, FakeListChatModel behavior
  were all verified live before being relied on).
- `git branch --show-current` before trusting any file content shown via system
  reminders — the branch has switched unexpectedly multiple times this session.
- All new tests must stay fully mocked except where a task explicitly requires real
  credentials (B4's actual RAGAS call, B5's CI eval run) — call those out explicitly
  as the deliberate exceptions they are, don't silently relax the constraint elsewhere.
