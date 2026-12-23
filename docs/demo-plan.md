# Demo plan for the project page (draft, 2026-12-22)

Goal: let a visitor *see* v1 vs v2 working on the portfolio page without the OpenAI bill
growing with traffic. Nothing here is built yet; this is the proposal.

## What exists today

`website/` (branch `feat/comic-oracle-website`) is a static case study plus a "battle"
replay of 5 manual Phase 2 checks (`runs.json`: question, rerank scores, outcome). It makes
**no API calls**, so it costs $0 however many people open it.

## Recommendation: two tiers, the free one first

### Tier 1: recorded replay of real eval runs ($0, ship with the page)

Extend the existing replay with real rows from `eval/results/` instead of 5 hand-picked
checks. Every eval row already records the question, the answer, the exact contexts the
model saw, rerank scores, and (agent runs) every tool call with its arguments. So the page
can show, for one question, **classic and agent side by side**:

- classic: the 5 chunks it retrieved, and the answer built from them;
- agent: "called `query_stats(type=fire, generation=1, min_stat=speed>90)`", the rows that
  came back, and the answer.

Pick about 8–10 questions that tell the story:
1. the Fire-types Speed filter (classic says "only Rapidash"; agent lists all 5);
2. the Snorlax/Chansey example (faithfulness 1.0, correctness 0.0);
3. a reworded question ("Pikachu's kryptonite");
4. an unanswerable one ("Mewtwo's favorite color") where both decline;
5. a plain question both get right (so it doesn't look rigged).

A small export script turns chosen result rows into `website/runs_v2.json`, so the page
only ever shows real recorded output, never typed-in answers.

**Cost: $0.** It's static hosting, it can't be abused, and it can't go down because of a
backend. It also tells the story better than a free-text box: a visitor who types "hi"
learns nothing.

### Tier 2 (optional, later): "ask your own question", hard-capped

Only if a live box is worth it. Per-question cost is tiny: measured about $0.00012
(classic) and about $0.0003 (agent, smoke test), so 1,000 questions cost $0.12–$0.30. The real
risks are abuse and hosting, not per-question cost. Guardrails, in order of importance:

1. **A separate OpenAI project and key with a hard monthly budget** (for example $5). If the cap is hit, the
   demo stops; your main key and account are untouched.
2. **A global daily cap** (for example 300 questions/day, about $0.10/day). Past it, the box shows
   "demo limit reached, here are recorded runs" and falls back to Tier 1.
3. **A per-visitor limit** (for example 5 questions/day per IP) and a bot check (Cloudflare
   Turnstile) before the first question.
4. **Input and output limits:** question ≤ 200 characters, `max_tokens` about 300 on the answer,
   the agent's existing 5-call limit.
5. **An answer cache:** a normalized question → stored answer. Preset question chips are served
   from the cache, so the most common clicks cost nothing.
6. **Classic by default, agent as a toggle,** so the cheaper path is the common one.
7. Langfuse tracing off or sampled in the public demo.

Hosting: the app needs the Chroma index and the cross-encoder (PyTorch), which needs more memory
than the smallest free tiers. Candidates to check: Hugging Face Spaces (free CPU, sleeps
when idle, slow first request) or a small paid container. Verify current free-tier limits
before choosing; this draft doesn't assume them.

## Open questions for you

- Tier 1 only, or Tier 1 now plus Tier 2 later?
- Which 8–10 questions should the replay show? The list above is a starting point.
