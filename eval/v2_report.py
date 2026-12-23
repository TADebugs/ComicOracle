"""Generate the v2 results tables from eval/results, so no number in the docs is typed by hand.

Usage:
  python -m eval.v2_report                       # print the tables
  python -m eval.v2_report --write docs/v2-decisions.md   # replace the generated block
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

BEGIN = "<!-- BEGIN GENERATED: python -m eval.v2_report --write docs/v2-decisions.md -->"
END = "<!-- END GENERATED -->"
MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
DATASETS = (("golden_dataset", "Golden set (88, Phase 3)"), ("golden_hard", "Hard set (28, v2)"))
PERCENT = {"keyword_accuracy", "retrieval_hit_rate", "decline_accuracy"}
COLUMNS = [
    ("faithfulness", "faithfulness"),
    ("factual_correctness", "factual corr."),
    ("keyword_accuracy", "keyword acc."),
    ("retrieval_hit_rate", "hit@5"),
    ("decline_accuracy", "decline acc."),
]

Key = tuple[str, str, str]


def _current_agent_prompt() -> str:
    from src.agent.agent import AGENT_CONFIG_VERSION

    return AGENT_CONFIG_VERSION


def collect_runs(
    results_dir: Path, current_agent_prompt: str | None = None
) -> dict[Key, list[dict[str, Any]]]:
    """Group v2-era result files by (pipeline, retrieval_mode, dataset stem). Phase 3 files
    predate the pipeline field and are skipped; latest.json is a copy, so it's skipped too.
    Agent runs made with an older prompt get their own key ("agent@agent_v1") so they are
    reported, never averaged in with the current prompt."""
    current_agent_prompt = current_agent_prompt or _current_agent_prompt()
    runs: dict[Key, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(results_dir.glob("run_*.json")):
        data = json.loads(path.read_text())
        config = data.get("config") or {}
        if "pipeline" not in config:
            continue
        pipeline = config["pipeline"]
        if pipeline == "agent" and config.get("prompt_version", current_agent_prompt) != current_agent_prompt:
            pipeline = f"agent@{config['prompt_version']}"
        key = (pipeline, config["retrieval_mode"], Path(config["dataset"]).stem)
        runs[key].append(data)
    return dict(runs)


def _values(runs: list[dict[str, Any]], getter) -> list[float]:
    return [v for v in (getter(run) for run in runs) if v is not None]


def _cell(values: list[float], percent: bool = False, digits: int = 3, unit: str = "") -> str:
    if not values:
        return "–"

    def fmt(v: float) -> str:
        return f"{v * 100:.1f}" if percent else f"{v:.{digits}f}"

    suffix = "%" if percent else unit
    mean = sum(values) / len(values)
    if len(values) == 1 or max(values) == min(values):
        return f"{fmt(mean)}{suffix}"
    return f"{fmt(mean)}{suffix} ({fmt(min(values))}–{fmt(max(values))})"


def _metric(runs, name):
    return _cell(_values(runs, lambda r: r["summary"]["overall"].get(name)), name in PERCENT)


def _perf(runs, name, digits, unit=""):
    return _cell(_values(runs, lambda r: r["performance"].get(name)), digits=digits, unit=unit)


def _ablation_table(runs: dict[Key, list], dataset: str) -> list[str]:
    head = "| retrieval | " + " | ".join(label for _, label in COLUMNS) + " | p50 latency |"
    lines = [head, "|" + "---|" * (len(COLUMNS) + 2)]
    for mode in MODES:
        group = runs.get(("classic", mode, dataset))
        if not group:
            continue
        cells = [_metric(group, name) for name, _ in COLUMNS]
        lines.append(f"| {mode} | " + " | ".join(cells) + f" | {_perf(group, 'p50_latency_ms', 0, ' ms')} |")
    return lines


def _pipeline_table(runs: dict[Key, list], dataset: str) -> list[str]:
    head = (
        "| pipeline | runs | " + " | ".join(label for _, label in COLUMNS)
        + " | p50 latency | cost / question | avg tool calls |"
    )
    lines = [head, "|" + "---|" * (len(COLUMNS) + 5)]
    older_agents = sorted(k[0] for k in runs if k[0].startswith("agent@") and k[2] == dataset)
    rows = [("classic (hybrid + rerank)", ("classic", "hybrid_rerank", dataset))]
    rows += [(f"agent, {name.split('@', 1)[1]} (superseded)", (name, "hybrid_rerank", dataset))
             for name in older_agents]  # fmt: skip
    rows.append(("agent, shipped (gather, then strict answer)", ("agent", "hybrid_rerank", dataset)))
    for label, key in rows:
        group = runs.get(key)
        if not group:
            continue
        cells = [_metric(group, name) for name, _ in COLUMNS]
        tools = _cell(_values(group, lambda r: r["summary"]["overall"].get("avg_tool_calls")), digits=2)
        lines.append(
            f"| {label} | {len(group)} | " + " | ".join(cells)
            + f" | {_perf(group, 'p50_latency_ms', 0, ' ms')} | ${_perf(group, 'avg_cost_usd', 6)} | {tools} |"
        )
    return lines


def _category_table(runs: dict[Key, list], dataset: str) -> list[str]:
    classic = runs.get(("classic", "hybrid_rerank", dataset)) or []
    agent = runs.get(("agent", "hybrid_rerank", dataset)) or []
    if not classic or not agent:
        return []
    categories = list(classic[0]["summary"]["by_category"])
    lines = [
        "| category | n | classic keyword acc. | agent keyword acc. | classic factual corr. | agent factual corr. |",
        "|---|---|---|---|---|---|",
    ]
    for cat in categories:
        def get(group, name, cat=cat):
            return _values(group, lambda r: (r["summary"]["by_category"].get(cat) or {}).get(name))

        n = classic[0]["summary"]["by_category"][cat]["n"]
        if cat == "unanswerable":
            lines.append(
                f"| {cat} (decline acc.) | {n} | {_cell(get(classic, 'decline_accuracy'), True)} | "
                f"{_cell(get(agent, 'decline_accuracy'), True)} | – | – |"
            )
            continue
        lines.append(
            f"| {cat} | {n} | {_cell(get(classic, 'keyword_accuracy'), True)} | "
            f"{_cell(get(agent, 'keyword_accuracy'), True)} | {_cell(get(classic, 'factual_correctness'))} | "
            f"{_cell(get(agent, 'factual_correctness'))} |"
        )
    return lines


def render_tables(runs: dict[Key, list]) -> str:
    out = [
        (
            "Generated from `eval/results/` by `python -m eval.v2_report`. Where a configuration "
            "ran more than once, cells show the mean and (min–max)."
        ),
        "",
        "### Retrieval ablation (classic pipeline)",
    ]
    for dataset, title in DATASETS:
        table = _ablation_table(runs, dataset)
        if len(table) > 2:
            out += ["", f"**{title}**", "", *table]
    out += ["", "### Classic vs agent"]
    for dataset, title in DATASETS:
        table = _pipeline_table(runs, dataset)
        if len(table) > 2:
            out += ["", f"**{title}**", "", *table]
    category = _category_table(runs, "golden_hard")
    if category:
        out += ["", "### Hard set by category", "", *category]
    return "\n".join(out)


def write_into(doc: Path, generated: str) -> None:
    text = doc.read_text()
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    doc.write_text(text[:start] + "\n" + generated + "\n" + text[end:])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--write", type=Path, default=None)
    args = parser.parse_args(argv)
    tables = render_tables(collect_runs(args.results_dir))
    if args.write:
        write_into(args.write, tables)
    else:
        print(tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
