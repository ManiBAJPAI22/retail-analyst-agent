"""Run the multi-turn conversations with and without conversation memory.

Each conversation is asked turn by turn to a fresh ConversationAgent. Turns are
scored like single questions (eval/scoring.py) against what they mean in
context. Opening turns and follow-ups are reported separately: memory should
only change follow-ups, so the openings double as a check that it does no harm.

    uv run python -m eval.run_conversations --agent full           # memory on
    uv run python -m eval.run_conversations --agent full --no-memory
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from analyst.agents.memory import ConversationAgent
from analyst.config import settings
from analyst.llm.client import LLMClient, QuotaExhausted
from analyst.tracing import setup_tracing, span
from eval.run_eval import AGENTS, DESCRIPTIONS, HERE, _git_commit
from eval.scoring import score, summarize

CONVERSATIONS = HERE / "conversations.jsonl"
console = Console()
app = typer.Typer(add_completion=False, help=__doc__)


def render(meta: dict[str, Any], parts: dict[str, dict[str, Any]], rewrites: dict[str, int]) -> str:
    def f(v: Any) -> str:
        return "n/a" if v is None else f"{100 * v:.1f}%"

    lines = [
        f"# Conversation run {meta['run_id']}",
        "",
        f"- Agent: {meta['agent']}; conversation memory: {'on' if meta['memory'] else 'off'}",
        f"- Model: `{meta['model']}` via {meta['provider']}",
        f"- Commit: `{meta['commit']}`, conversations sha256 `{meta['conversations_sha256'][:12]}`",
        f"- {meta['conversations']} conversations, {meta['turns']} turns",
        "",
        "| Turns | n | SQL exec acc. | Answer acc. | P@10 | Cited | Citations valid |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in parts.items():
        a = s["all"]
        lines.append(
            f"| {name} | {a['questions']} | {f(a['sql_exec_accuracy'])} | "
            f"{f(a['answer_accuracy'])} | {f(a['precision_at_10'])} | {f(a['cited_any_rate'])} | "
            f"{f(a['citations_valid_rate'])} |"
        )
    lines += [
        "",
        f"Follow-ups rewritten: {rewrites['rewritten']}; rewrites rejected: "
        f"{rewrites['rejected']}; follow-ups passed through unchanged: {rewrites['unchanged']}.",
        "Each turn is scored against what it means in context (eval/build_conversations.py).",
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    agent_name: str = typer.Option("full", "--agent", help="multi_agent or full."),
    memory: bool = typer.Option(True, "--memory/--no-memory"),
    provider: str = typer.Option("", help="ollama or groq (default: LLM_PROVIDER)."),
) -> None:
    if provider:
        settings.llm_provider = provider  # type: ignore[assignment]
    llm = LLMClient.from_settings()
    convs = [json.loads(line) for line in CONVERSATIONS.read_text().splitlines() if line.strip()]
    commit = _git_commit()
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    model_slug = llm.model.replace("/", "_").replace(":", "-")
    tag = "memory" if memory else "nomemory"
    run_id = f"{stamp}_conv_{agent_name}_{tag}_{settings.llm_provider}_{model_slug}"
    runs_dir = HERE / "runs" / run_id
    runs_dir.mkdir(parents=True, exist_ok=True)
    setup_tracing(project=f"conversations-{agent_name}-{tag}")

    agent = ConversationAgent(AGENTS[agent_name](llm), llm, memory=memory)
    opening: list[dict[str, Any]] = []
    follow: list[dict[str, Any]] = []
    rewrites = {"rewritten": 0, "rejected": 0, "unchanged": 0}
    started = time.monotonic()
    with (runs_dir / "traces.jsonl").open("w") as out:
        for conv in convs:
            agent.reset()
            for i, turn in enumerate(conv["turns"]):
                try:
                    with span(f"conversation {turn['id']}", "CHAIN", input_value=turn["question"]):
                        trace = agent.ask(turn["question"])
                except QuotaExhausted as e:
                    console.print(f"[yellow]Stopped at {turn['id']}: {e}. Rerun later.[/yellow]")
                    raise SystemExit(3) from e
                last = trace.last_ok_sql
                last_ok = {"columns": last.columns, "rows": last.rows} if last else None
                s = score(turn, trace.to_dict(), last_ok)
                (opening if i == 0 else follow).append(s)
                if i > 0:
                    key = ("rewritten" if trace.notes.get("rewritten") else
                           "rejected" if trace.notes.get("rewrite_rejected") else "unchanged")
                    rewrites[key] += 1
                out.write(json.dumps({"id": turn["id"], "trace": trace.to_dict(), "score": s},
                                     default=str) + "\n")
                sent = trace.notes.get("standalone_question", turn["question"])
                marks = f"sql={s.get('sql_correct')} ans={s.get('answer_correct')}"
                console.print(f"{turn['id']:6} {marks} | sent: {sent[:90]}")

    meta = {
        "run_id": run_id, "agent": DESCRIPTIONS[agent_name], "memory": memory,
        "provider": settings.llm_provider, "model": llm.model, "commit": commit,
        "conversations": len(convs), "turns": len(opening) + len(follow),
        "conversations_sha256": hashlib.sha256(CONVERSATIONS.read_bytes()).hexdigest(),
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "run_seconds": round(time.monotonic() - started, 1),
    }
    parts = {"opening": summarize(opening), "follow-up": summarize(follow),
             "all": summarize(opening + follow)}
    results = Path(HERE / "results")
    results.mkdir(exist_ok=True)
    (results / f"{run_id}.json").write_text(json.dumps(
        {"meta": meta, "summary": parts, "rewrites": rewrites,
         "scores": opening + follow}, indent=2, default=str))
    md = render(meta, parts, rewrites)
    (results / f"{run_id}.md").write_text(md)
    console.print(md)


if __name__ == "__main__":
    app()
