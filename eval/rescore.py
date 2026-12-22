"""Re-score a finished run from its traces, without calling any model.

Scores are a function of the trace and the question set. When the scorer
changes (a bug fix), every earlier run can be re-scored so all reported numbers
use the same rules. The final SQL of each trace is re-executed read-only to get
its rows (the warehouse is generated deterministically).

Refuses to run if the question file has changed since the run, because the
trace answered the old questions.

    uv run python -m eval.rescore 20261221T115156Z_sql_analyst_ollama_qwen2.5-coder-7b
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import typer
from rich.console import Console

from analyst.tools.sql import SqlRunner
from eval.run_eval import HERE, QUESTION_SETS, _git_commit, render_markdown
from eval.scoring import score, summarize

console = Console()
app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(run_id: str) -> None:
    result_path = HERE / "results" / f"{run_id}.json"
    traces_path = HERE / "runs" / run_id / "traces.jsonl"
    result = json.loads(result_path.read_text())
    meta = result["meta"]
    questions_path = QUESTION_SETS[meta.get("question_set", "dev")]
    current_sha = hashlib.sha256(questions_path.read_bytes()).hexdigest()
    if meta["questions_sha256"] != current_sha:
        raise SystemExit(
            f"{run_id} answered a different question file "
            f"({meta['questions_sha256'][:12]} vs {current_sha[:12]}); not re-scoring."
        )
    questions = {
        q["id"]: q for q in (json.loads(line) for line in questions_path.read_text().splitlines())
    }
    runner = SqlRunner()
    scores: list[dict[str, Any]] = []
    changed = []
    old = {s["id"]: s for s in result["scores"]}
    for line in traces_path.read_text().splitlines():
        rec = json.loads(line)
        trace = rec["trace"]
        last_ok = None
        if sql := trace.get("last_ok_sql"):
            res = runner.run(sql)
            if res.ok:
                last_ok = {"columns": res.columns, "rows": res.rows}
        s = score(questions[rec["id"]], trace, last_ok)
        scores.append(s)
        diffs = {k: (old[rec["id"]].get(k), v) for k, v in s.items()
                 if k in ("sql_correct", "answer_correct") and old[rec["id"]].get(k) != v}
        if diffs:
            changed.append((rec["id"], diffs))

    meta["rescored_at"] = datetime.now(tz=UTC).isoformat()
    meta["scorer_commit"] = _git_commit()
    summary = summarize(scores)
    result_path.write_text(
        json.dumps({"meta": meta, "summary": summary, "scores": scores}, indent=2, default=str)
    )
    (HERE / "results" / f"{run_id}.md").write_text(render_markdown(meta, summary))
    for qid, diffs in changed:
        console.print(f"{qid}: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in diffs.items()))
    console.print(f"re-scored {len(scores)} questions; {len(changed)} changed")


if __name__ == "__main__":
    app()
