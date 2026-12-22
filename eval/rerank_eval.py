"""Does reranking improve review retrieval? Precision@10 on the evaluation's review questions.

For every review and combined question in the dev and held-out sets, hybrid
search over the agents' 100,000-review index returns its top 50, and the top
10 are taken three ways: in hybrid order, after the base reranker
(`BAAI/bge-reranker-base`), and after the fine-tuned one
(training/train_reranker.py). Relevance is the same keyword-rule gold set as
the end-to-end evaluation, so precision is a lower bound. Search is
unfiltered here (no planner), to measure ranking alone.

The candidates are exported once (`export`) so scoring can run where a GPU
is, on exactly the same lists (training/modal_app.py::reranker); `local`
scores here.

    uv run python -m eval.rerank_eval export
    uv run python -m eval.rerank_eval local
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer

from eval.run_eval import QUESTION_SETS
from training.rerank_score import score

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_FILE = ROOT / "training" / "data" / "rerank_candidates.json"
FINE_TUNED = ROOT / "adapters" / "reranker-ft"
OUT = ROOT / "eval" / "results" / "rerank"
N_CANDIDATES = 50

app = typer.Typer(add_completion=False, help=__doc__)


def review_questions() -> list[dict[str, Any]]:
    out = []
    for name, path in QUESTION_SETS.items():
        for line in path.read_text().splitlines():
            q = json.loads(line)
            if q.get("gold_review_ids"):
                out.append({**q, "set": name})
    return out


def build_candidates() -> list[dict[str, Any]]:
    from analyst.retrieval.index import passage_text
    from analyst.retrieval.search import ReviewSearch

    search = ReviewSearch()
    out = []
    for q in review_questions():
        hits = search.search(q["question"], k=N_CANDIDATES, candidates=N_CANDIDATES)
        out.append({"id": q["id"], "set": q["set"], "question": q["question"],
                    "gold": q["gold_review_ids"], "ids": [h.review_id for h in hits],
                    "passages": [passage_text(h.payload.get("title"),
                                              str(h.payload.get("text", ""))) for h in hits]})
    return out


def write_result(rows: list[dict[str, Any]], meta: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    path = OUT / f"{stamp}.json"
    path.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    return path


@app.command()
def export() -> None:
    cands = build_candidates()
    CANDIDATES_FILE.write_text(json.dumps(cands))
    print(f"{len(cands)} questions -> {CANDIDATES_FILE.relative_to(ROOT)}")


@app.command()
def local() -> None:
    cands = json.loads(CANDIDATES_FILE.read_text()) if CANDIDATES_FILE.exists() \
        else build_candidates()
    rerankers = {"base reranker": "BAAI/bge-reranker-base"}
    if (FINE_TUNED / "model.safetensors").exists():
        rerankers["fine-tuned reranker"] = str(FINE_TUNED)
    rows = score(cands, rerankers)
    for r in rows:
        print(r)
    path = write_result(rows, {"questions": len(cands), "candidates": N_CANDIDATES,
                               "k": 10, "where": "laptop (MPS)"})
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    app()
