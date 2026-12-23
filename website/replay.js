// Eval replay: renders recorded rows from runs_v2.json (built by `python -m eval.export_demo`).
// Everything shown is copied from committed eval result files; this script only lays it out.

const $ = (id) => document.getElementById(id);

const DATASET_LABEL = { golden: "Original 88 questions", hard: "Hard 28 questions" };
const CATEGORY_LABEL = {
  type: "Type lookup",
  filter: "Filter",
  superlative: "Superlative",
  multi_hop: "Multi-step",
  paraphrase: "Reworded",
  unanswerable: "Unanswerable",
};

let data = null;
let current = 0;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

const pct = (x) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
const score = (x) => (x == null ? "–" : x.toFixed(2));

function verdict(item, run) {
  if (item.category === "unanswerable") {
    return run.declined
      ? { kind: "right", label: "Declined correctly" }
      : { kind: "wrong", label: "Answered anyway" };
  }
  if (run.declined) return { kind: "wrong", label: "Declined" };
  if (run.keyword_hit) return { kind: "right", label: "Right" };
  if ((run.factual_correctness ?? 0) > 0) return { kind: "partial", label: "Partly right" };
  return { kind: "wrong", label: "Wrong" };
}

function formatArgs(args) {
  return Object.entries(args)
    .map(([key, value]) => `${key}=${typeof value === "string" ? `"${value}"` : JSON.stringify(value)}`)
    .join(", ");
}

function classicSteps(run) {
  const best = run.top_rerank_score;
  const steps = [
    el("li", { text: "Searched with keywords and meaning, then reranked 15 passages down to 5." }),
    el("li", {}, "Best passage relevance: ", el("strong", { class: "num", text: score(best) }),
      el("span", { class: "hint", text: " (below 0 counts as nothing relevant)" })),
  ];
  if (run.declined && best < 0) steps.push(el("li", { text: "Nothing cleared 0, so it declined without calling the model." }));
  else if (run.declined) steps.push(el("li", { text: "The model read the 5 passages and declined." }));
  else steps.push(el("li", { text: "The model answered from the 5 passages." }));
  return el("ol", { class: "steps" }, ...steps);
}

function agentSteps(run) {
  const calls = run.tool_calls;
  if (!calls.length) {
    return el("ol", { class: "steps" }, el("li", { text: "Decided no tool could help and declined without searching." }));
  }
  const items = calls.map((call) =>
    el("li", { class: "call" },
      el("code", {}, el("span", { class: "fn", text: call.name }), `(${formatArgs(call.args)})`),
      el("span", { class: call.has_data ? "found" : "empty", text: call.has_data ? "found data" : "found nothing" })),
  );
  const anyData = calls.some((call) => call.has_data);
  items.push(el("li", {
    text: anyData
      ? "A separate call with the strict answer prompt wrote the answer from what the tools returned."
      : "No tool found anything, so it declined without an answer call.",
  }));
  return el("ol", { class: "steps" }, ...items);
}

function evidence(run) {
  const count = run.contexts.length;
  if (!count) return el("p", { class: "no-evidence", text: "No evidence reached the answer step." });
  const list = el("ol", { class: "evidence-list" }, ...run.contexts.map((text) => el("li", { text })));
  return el("details", { class: "evidence" },
    el("summary", { text: `Evidence it answered from (${count})` }), list);
}

function lane(item, run, kind) {
  const v = verdict(item, run);
  const answer = el("div", { class: "answer" },
    el("span", { class: `stamp stamp-${v.kind}`, text: v.label }),
    el("p", { class: "answer-text", text: run.answer }));
  const scores = run.declined
    ? null
    : el("dl", { class: "scores" },
        el("div", {}, el("dt", { text: "Faithful to its evidence" }), el("dd", { class: "num", text: score(run.faithfulness) })),
        el("div", {}, el("dt", { text: "Factually correct" }), el("dd", { class: "num", text: score(run.factual_correctness) })));
  return [kind === "classic" ? classicSteps(run) : agentSteps(run), answer, scores, evidence(run)];
}

function renderScoreboard() {
  const body = $("scoreboard-body");
  body.replaceChildren();
  const rows = [];
  for (const dataset of ["golden", "hard"]) {
    const runs = data.runs[dataset];
    rows.push(el("tr", { class: "group-row" }, el("th", { colspan: "3", scope: "colgroup", text: DATASET_LABEL[dataset] })));
    rows.push(el("tr", {}, el("th", { scope: "row", text: "Answers with the expected facts" }),
      el("td", { class: "num", text: pct(runs.classic.overall.keyword_accuracy) }),
      el("td", { class: "num", text: pct(runs.agent.overall.keyword_accuracy) })));
    rows.push(el("tr", {}, el("th", { scope: "row", text: "Unanswerable questions declined" }),
      el("td", { class: "num", text: pct(runs.classic.overall.decline_accuracy) }),
      el("td", { class: "num", text: pct(runs.agent.overall.decline_accuracy) })));
  }
  const cost = (run) => (run.avg_cost_usd == null ? "–" : `$${run.avg_cost_usd.toFixed(5)}`);
  rows.push(el("tr", { class: "group-row" }, el("th", { colspan: "3", scope: "colgroup", text: "Cost per question" })));
  rows.push(el("tr", {}, el("th", { scope: "row", text: "Original 88 questions" }),
    el("td", { class: "num", text: cost(data.runs.golden.classic) }),
    el("td", { class: "num", text: cost(data.runs.golden.agent) })));
  body.append(...rows);
}

function renderList() {
  const list = $("question-list");
  list.replaceChildren();
  for (const [group, label] of Object.entries(data.groups)) {
    const members = data.questions.map((q, i) => [q, i]).filter(([q]) => q.group === group);
    if (!members.length) continue;
    const ul = el("ul");
    for (const [q, i] of members) {
      ul.append(el("li", {}, el("button", { type: "button", class: "q-button", "data-index": String(i), text: q.question })));
    }
    list.append(el("div", { class: `q-group q-group-${group}` }, el("h3", { text: label }), ul));
  }
  list.addEventListener("click", (event) => {
    const button = event.target.closest(".q-button");
    if (button) show(Number(button.dataset.index), true);
  });
}

function show(index, fromUser = false) {
  current = (index + data.questions.length) % data.questions.length;
  const item = data.questions[current];
  $("question-meta").textContent = `${CATEGORY_LABEL[item.category] ?? item.category} question, from the ${DATASET_LABEL[item.dataset].toLowerCase()}`;
  $("question-text").textContent = item.question;
  $("expected-text").textContent = item.category === "unanswerable"
    ? "Decline. The data doesn't cover this."
    : item.reference;
  $("classic-lane").replaceChildren(...lane(item, item.classic, "classic").filter(Boolean));
  $("agent-lane").replaceChildren(...lane(item, item.agent, "agent").filter(Boolean));
  $("note-text").textContent = item.note;
  $("position").textContent = `${current + 1} of ${data.questions.length}`;
  for (const button of document.querySelectorAll(".q-button")) {
    const active = Number(button.dataset.index) === current;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
  if (fromUser) history.replaceState(null, "", `#${item.id}`);
}

function renderSources() {
  const files = Object.values(data.runs).flatMap((runs) => Object.values(runs));
  const shas = [...new Set(files.map((run) => run.git_sha))].join(", ");
  $("sources-text").textContent =
    `Recorded with gpt-4o-mini; scores from a gpt-4o-mini judge (RAGAS). Classic: the hybrid search + reranker configuration. ` +
    `Agent: the shipped version, first of its two runs on each question set. Result files from commits ${shas}.`;
}

async function init() {
  try {
    const response = await fetch("./runs_v2.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data = await response.json();
  } catch (error) {
    $("question-text").textContent = "The recorded runs didn't load. Serve this folder over HTTP and reload the page.";
    $("scoreboard-body").replaceChildren(el("tr", {}, el("td", { colspan: "3", text: "Not loaded." })));
    console.error(error);
    return;
  }
  renderScoreboard();
  renderList();
  renderSources();
  $("prev").addEventListener("click", () => show(current - 1, true));
  $("next").addEventListener("click", () => show(current + 1, true));
  const indexFromHash = () => data.questions.findIndex((q) => `#${q.id}` === location.hash);
  window.addEventListener("hashchange", () => {
    const index = indexFromHash();
    if (index >= 0) show(index);
  });
  const fromHash = indexFromHash();
  show(fromHash >= 0 ? fromHash : 0);
}

init();
