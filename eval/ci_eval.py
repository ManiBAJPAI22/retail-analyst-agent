"""Evaluation in CI: replay recorded model responses, with no model and no network.

The SQL analyst agent answers the warehouse questions of the dev and held-out
sets (48; two whose rows tie at a LIMIT are left out, see questions()). Its model
responses were recorded once, here, into eval/ci_cache/. In CI the warehouse
is regenerated (DuckDB's TPC-DS generator is deterministic: every warehouse
gold answer reproduces), the schema is retrieved on the CPU, and every model
call must be answered from the recording. A call that is not (because a
prompt changed) fails the run instead of reaching a model, and so does any
drop in accuracy below the recorded level in eval/ci_expected.json.

This guards everything around the model: schema retrieval, prompts, the join
check, SQL execution and scoring. It cannot detect a change in the model.

    uv run python -m eval.ci_eval --record   # here, with the full cache: writes the recording
    uv run python -m eval.ci_eval            # in CI: replay only
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import typer

from analyst.config import settings
from analyst.llm.client import DiskCache, LLMClient
from eval.run_eval import QUESTION_SETS
from eval.scoring import score, summarize

HERE = Path(__file__).parent
CI_CACHE = HERE / "ci_cache"
EXPECTED = HERE / "ci_expected.json"

app = typer.Typer(add_completion=False, help=__doc__)


class CacheMiss(RuntimeError):
    pass


class ReplayOnly:
    """A model backend that refuses every call: replays must come from the recording."""

    def create(self, **request: Any) -> Any:
        msgs = request["messages"]
        raise CacheMiss(f"call {len(msgs) // 2 + 1}, last message: "
                        + " ".join(str(msgs[-1]["content"]).split())[:300])


class CopyingCache(DiskCache):
    """Reads the recording, falling back to the full cache and copying what it uses."""

    def __init__(self, root: Path, source: DiskCache) -> None:
        super().__init__(root)
        self.source = source

    def get(self, key: str) -> dict[str, Any] | None:
        hit = super().get(key)
        if hit is None and (hit := self.source.get(key)) is not None:
            self.put(key, hit)
        return hit


# Questions whose recorded model query returns tied rows at its LIMIT, so which rows
# come back differs between machines even with one thread, changing the answer prompt.
# Found by replaying on GitHub's runner; the gold query itself has no tie here.
UNSTABLE = {
    "H12": "the model sorts single sale lines by quantity (many tie at the maximum) "
           "instead of totalling units per item",
}


def questions() -> list[dict[str, Any]]:
    out = []
    for path in QUESTION_SETS.values():
        # Questions whose top N contains ties are left out: a model query without a
        # tie-break returns the tied rows in any order, which changes the answer prompt
        # (W17 did so between two identical warehouses), so it cannot be replayed.
        out += [q for line in path.read_text().splitlines() if line.strip()
                for q in [json.loads(line)]
                if q["group"] == "warehouse" and not q.get("ties_within_top")
                and q["id"] not in UNSTABLE]
    return out


@app.command()
def main(
    record: bool = typer.Option(False, help="Write the recording (needs the full cache)."),
) -> None:
    from analyst.agents.sql_analyst import SqlAnalystAgent

    os.environ.setdefault("EMBED_DEVICE", "cpu")  # the same device here and in CI
    os.environ.setdefault("DUCKDB_THREADS", "1")  # the same row order on every machine
    cache: DiskCache = (CopyingCache(CI_CACHE, DiskCache(settings.resolved_cache_dir()))
                        if record else DiskCache(CI_CACHE))
    llm = LLMClient(base_url=settings.ollama_base_url, api_key="ollama",
                    model=settings.ollama_model, cache=cache,
                    backend=None if record else ReplayOnly())  # recording may ask Ollama
    agent = SqlAnalystAgent(llm)
    scores, misses = [], []
    for q in questions():
        try:
            trace = agent.run(q["question"])
        except CacheMiss as e:  # report every miss, not just the first
            misses.append(q["id"])
            print(f"MISS {q['id']}: {e}")
            continue
        last = trace.last_ok_sql
        scores.append(score(q, trace.to_dict(),
                            {"columns": last.columns, "rows": last.rows} if last else None))
    if misses:
        raise SystemExit(f"{len(misses)} questions needed a model call not in the recording "
                         f"(a prompt changed): {', '.join(misses)}. If the change is intended, "
                         "re-record with `python -m eval.ci_eval --record`.")
    s = summarize(scores)["all"]
    got = {"questions": len(scores), "sql_exec_accuracy": s["sql_exec_accuracy"],
           "answer_accuracy": s["answer_accuracy"]}
    print(json.dumps(got, indent=2))
    if record:
        EXPECTED.write_text(json.dumps(got, indent=2) + "\n")
        print(f"recorded {len(list(CI_CACHE.rglob('*.json')))} responses and {EXPECTED.name}")
        return
    want = json.loads(EXPECTED.read_text())
    for k in ("sql_exec_accuracy", "answer_accuracy"):
        if got[k] < want[k]:
            raise SystemExit(f"{k} fell from {want[k]} to {got[k]}")
    print("matches the recorded accuracy")


if __name__ == "__main__":
    app()
