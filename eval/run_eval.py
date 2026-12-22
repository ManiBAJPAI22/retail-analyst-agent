"""Run the baseline agent on the evaluation questions and score it.

Writes, per run:
  eval/runs/<run_id>/traces.jsonl   full traces (gitignored: they contain review text)
  eval/results/<run_id>.json        scores per question and summary (committed)
  eval/results/<run_id>.md          summary table (committed)

Each run records the model, the git commit and a hash of the question file, so
every reported number traces back to the run that produced it. LLM responses are
cached, so rerunning after a quota stop resumes for free.

    uv run python -m eval.run_eval                         # provider from .env
    uv run python -m eval.run_eval --provider groq
    uv run python -m eval.run_eval --ids W01,R01,C02       # a subset
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from analyst.agents.baseline import BaselineAgent, Trace
from analyst.agents.graph import MultiAgent
from analyst.agents.sql_analyst import SqlAnalystAgent
from analyst.config import settings
from analyst.llm.client import DiskCache, LLMClient, QuotaExhausted
from analyst.tracing import setup_tracing, span
from eval.scoring import score, summarize

HERE = Path(__file__).parent
QUESTIONS = HERE / "questions.jsonl"  # the dev set
QUESTION_SETS = {"dev": QUESTIONS, "heldout": HERE / "heldout.jsonl"}
console = Console()
AGENTS: dict[str, Any] = {
    "baseline": BaselineAgent,
    "sql_analyst": SqlAnalystAgent,
    "multi_agent": lambda llm, sql_llm=None: MultiAgent(llm, sql_llm=sql_llm),
    "full": lambda llm, sql_llm=None: MultiAgent(llm, reviewer=True, sql_llm=sql_llm),
}
DESCRIPTIONS = {
    "baseline": "baseline (single agent, no reviewer)",
    "sql_analyst": "sql_analyst (schema retrieval + error retries, warehouse only)",
    "multi_agent": "multi_agent (planner + SQL analyst + review researcher, no reviewer)",
    "full": "full (planner + SQL analyst + review researcher + reviewer)",
}
app = typer.Typer(add_completion=False, help=__doc__)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        # Tracked changes only: new result files are untracked and do not change the code.
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True,
        )
        return out + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_questions(ids: str, group: str, path: Path = QUESTIONS) -> list[dict[str, Any]]:
    qs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if ids:
        wanted = {i.strip() for i in ids.split(",")}
        qs = [q for q in qs if q["id"] in wanted]
    if group:
        qs = [q for q in qs if q["group"] == group]
    return qs


def render_markdown(meta: dict[str, Any], summary: dict[str, Any]) -> str:
    def f(v: Any, pct: bool = True) -> str:
        if v is None:
            return "n/a"
        return f"{100 * v:.1f}%" if pct else f"{v}"

    lines = [
        f"# Eval run {meta['run_id']}",
        "",
        f"- Agent: {meta['agent']}",
        f"- Model: `{meta['model']}` via {meta['provider']}"
        + (f"; SQL analyst: `{meta['sql_model']}`"
           if meta.get("sql_model") not in (None, meta["model"]) else ""),
        f"- Commit: `{meta['commit']}`, questions sha256 `{meta['questions_sha256'][:12]}`",
        f"- Questions: {meta['questions']} ({meta.get('question_set', 'dev')} set)",
        "",
        "| Group | Qs | SQL exec acc. | Answer acc. | Used SQL | P@10 | R@10 | Cited | "
        "Citations valid | Completed | p50 s | p95 s | Recovered calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        lines.append(
            f"| {name} | {s['questions']} | {f(s['sql_exec_accuracy'])} | "
            f"{f(s['answer_accuracy'])} | {f(s['used_sql_rate'])} | {f(s['precision_at_10'])} | "
            f"{f(s['recall_at_10'])} | {f(s['cited_any_rate'])} | {f(s['citations_valid_rate'])} | "
            f"{f(s['completed_rate'])} | {f(s['p50_seconds'], False)} | "
            f"{f(s['p95_seconds'], False)} | {s['recovered_calls']}/{s['llm_calls']} |"
        )
    lines += [
        "",
        "Definitions are in `eval/scoring.py`. Review gold sets come from keyword rules",
        "(`eval/build_questions.py`), so retrieval scores against them are a lower bound.",
        "Latency is model time plus tool time per question (rate-limit waits excluded).",
    ]
    rv = summary.get("all", {})
    if rv.get("sql_exec_accuracy_lenient") is not None:
        lines += [
            "",
            f"Lenient scores (all questions): SQL {f(rv['sql_exec_accuracy_lenient'])}, "
            f"answers {f(rv['answer_accuracy_lenient'])}. These accept a result without "
            "its supporting columns, plural labels, and one-character typos in multi-word "
            "labels; the strict scores above are the headline numbers.",
        ]
    if rv.get("reviewer_flag_rate") is not None:
        lines += [
            "",
            f"Reviewer: flagged {100 * rv['reviewer_flag_rate']:.1f}% of first answers; "
            f"{100 * rv['reviewer_final_ok_rate']:.1f}% of final answers passed its checks.",
        ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    provider: str = typer.Option("", help="ollama or groq (default: LLM_PROVIDER in .env)"),
    ids: str = typer.Option("", help="Comma-separated question IDs to run."),
    group: str = typer.Option("", help="warehouse, reviews or both."),
    tag: str = typer.Option("", help="Optional label added to the run id."),
    question_set: str = typer.Option("dev", "--set", help="dev or heldout."),
    base_url: str = typer.Option("", help="OpenAI-compatible endpoint for every role (vLLM)."),
    model: str = typer.Option("", help="Model name at --base-url."),
    sql_model: str = typer.Option("", help="Another model at --base-url for the SQL analyst."),
    agent_name: str = typer.Option(
        "baseline", "--agent",
        help="baseline, sql_analyst (warehouse only), multi_agent or full.",
    ),
) -> None:
    if agent_name not in AGENTS:
        raise SystemExit(f"unknown agent {agent_name!r}; choose from {sorted(AGENTS)}")
    if agent_name == "sql_analyst" and not group and not ids:
        group = "warehouse"  # it answers from the warehouse only
    if provider:
        settings.llm_provider = provider  # type: ignore[assignment]
    if base_url:  # e.g. vLLM on Modal; the key comes from VLLM_API_KEY in .env
        def at(name: str) -> LLMClient:
            return LLMClient(base_url=base_url, api_key=settings.vllm_api_key or "not-needed",
                             model=name, cache=DiskCache(settings.resolved_cache_dir()))
        llm = at(model)
        sql_llm = at(sql_model) if sql_model else None
    else:
        llm, sql_llm = LLMClient.from_settings(), None
    if sql_llm is not None and agent_name not in ("multi_agent", "full"):
        raise SystemExit("--sql-model needs --agent multi_agent or full")
    if question_set not in QUESTION_SETS:
        raise SystemExit(f"unknown set {question_set!r}; choose from {sorted(QUESTION_SETS)}")
    questions_path = QUESTION_SETS[question_set]
    questions = load_questions(ids, group, questions_path)
    if not questions:
        raise SystemExit("no questions selected")

    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    model_slug = llm.model.replace("/", "_").replace(":", "-") + (
        f"-sql-{sql_llm.model}" if sql_llm is not None else "")
    provider_tag = "vllm" if base_url else settings.llm_provider
    set_tag = "" if question_set == "dev" else question_set
    parts = (stamp, agent_name, set_tag, provider_tag, model_slug, tag)
    run_id = "_".join(p for p in parts if p)
    runs_dir = HERE / "runs" / run_id
    runs_dir.mkdir(parents=True, exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)

    commit = _git_commit()  # at start: the code this run actually executes
    if commit.endswith("-dirty"):
        console.print("[yellow]Uncommitted changes: results will be marked -dirty.[/yellow]")
    if setup_tracing(project=f"{agent_name}-{settings.llm_provider}"):
        console.print(f"Tracing to Phoenix: {settings.phoenix_collector_endpoint}")
    agent = AGENTS[agent_name](llm, sql_llm) if sql_llm is not None else AGENTS[agent_name](llm)
    scores: list[dict[str, Any]] = []
    started = time.monotonic()
    with (runs_dir / "traces.jsonl").open("w") as traces:
        for i, q in enumerate(questions, 1):
            try:
                with span(f"eval {q['id']}", "CHAIN", input_value=q["question"],
                          **{"eval.question_id": q["id"], "eval.group": q["group"],
                             "eval.run_id": run_id}) as qspan:
                    try:
                        trace = agent.run(q["question"])
                    except QuotaExhausted:
                        raise
                    except Exception as e:  # a crash is a failed answer, not the end of the run
                        trace = Trace(question=q["question"], stop_reason="error")
                        trace.notes["error"] = f"{type(e).__name__}: {e}"
                        console.print(f"[red]{q['id']} raised {trace.notes['error']}[/red]")
                    last = trace.last_ok_sql
                    last_ok = {"columns": last.columns, "rows": last.rows} if last else None
                    s = score(q, trace.to_dict(), last_ok)
                    for k in ("sql_correct", "answer_correct", "precision_at_10", "cited_any"):
                        if s.get(k) is not None:
                            qspan.set_attribute(f"eval.{k}", s[k])
            except QuotaExhausted as e:
                console.print(
                    f"[yellow]Stopped at {q['id']} ({i - 1} of {len(questions)} done): {e}.\n"
                    "No results written. Rerun the same command later: answered questions "
                    "replay from the cache at no cost and the run continues.[/yellow]"
                )
                raise SystemExit(3) from e
            scores.append(s)
            traces.write(json.dumps({"id": q["id"], "trace": trace.to_dict(), "score": s},
                                    default=str) + "\n")
            traces.flush()
            marks = " ".join(
                f"{k}={'Y' if v else 'n'}" for k, v in s.items()
                if k in ("sql_correct", "answer_correct", "cited_any") and v is not None
            )
            p10 = s.get("precision_at_10")
            console.print(
                f"[{i:>2}/{len(questions)}] {q['id']} {trace.stop_reason:<9} {marks}"
                f"{f' P@10={p10:.2f}' if p10 is not None else ''} ({trace.latency_seconds:.0f}s"
                f"{', cached' if trace.cached_calls == trace.llm_calls else ''})"
            )

    meta = {
        "run_id": run_id,
        "agent": DESCRIPTIONS[agent_name],
        "provider": provider_tag,
        "model": llm.model,
        "sql_model": sql_llm.model if sql_llm is not None else llm.model,
        "base_url": base_url or None,
        "commit": commit,
        "questions": len(questions),
        "question_set": question_set,
        "questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        "subset": ids or group or "all",
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "run_seconds": round(time.monotonic() - started, 1),
    }
    summary = summarize(scores)
    result = {"meta": meta, "summary": summary, "scores": scores}
    (HERE / "results" / f"{run_id}.json").write_text(json.dumps(result, indent=2, default=str))
    md = render_markdown(meta, summary)
    (HERE / "results" / f"{run_id}.md").write_text(md)
    console.print(md)


if __name__ == "__main__":
    app()
