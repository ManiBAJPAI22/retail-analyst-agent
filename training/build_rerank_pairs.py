"""Training pairs for the review reranker: generated questions with hard negatives.

Reviews come from the 1-million scale sample (data/reviews_scale.py), not the
agents' 100,000, so the reranker never trains on a passage it is evaluated
on. For each review a model writes one question a shopper or analyst might
ask that the review answers (the local 7B through Ollama, in batches;
responses cached, so a stopped run resumes). Each question gets:

* its review as the positive;
* two hard negatives: reviews of other products that dense search ranks
  highly for the question (from the scale collection on the Qdrant server);
* one random negative.

Questions close to an evaluation question are dropped, as for the SQL data.

    uv run python -m training.build_rerank_pairs --n 2000
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import duckdb
import typer

from analyst.config import settings
from analyst.llm.client import DiskCache, LLMClient
from training.build_sql_dataset import SIMILARITY_LIMIT, jaccard, load_eval, tokens

ROOT = Path(__file__).resolve().parents[1]
SCALE = ROOT / "data" / "reviews" / "scale"
OUT = Path(__file__).parent / "data" / "rerank_pairs.jsonl"
BATCH = 10
SYSTEM = """\
For each numbered product review, write one question that a retail analyst
might ask about what customers say, and that this review answers: a
complaint, a strength or a problem it describes. Name the type of product
(for example "sheets", "charger", "coffee maker"); never write "the product".
Phrase it like: "Do customers say the charger stops working?" or "What do
customers like about these sheets?". Do not copy the review's sentences.
Reply with the same numbering, one question per line, and nothing else.
"""
# Words that do not tie a question to a particular review.
GENERIC = {"product", "products", "review", "reviewer", "reviewers", "customer", "customers",
           "quality", "issue", "issues", "problem", "problems", "design", "functionality",
           "experience", "pros", "cons", "main", "drawback", "like", "dislike", "complain",
           "about", "with", "what", "does", "item", "items", "purchase", "user", "users",
           "have", "this", "that", "these", "those", "there", "they", "were", "been", "from",
           "would", "could", "some", "well", "good", "much", "many", "when", "their"}
_LINE = re.compile(r"^\s*(\d+)[.)]\s*(.+?)\s*$")

app = typer.Typer(add_completion=False, help=__doc__)


def sample_reviews(n: int, seed: int) -> list[dict[str, Any]]:
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT row_number() OVER (ORDER BY review_id) - 1 AS point_id, review_id, "
        f"parent_asin, title, text FROM '{SCALE}/*.parquet' ORDER BY review_id").fetchall()
    keep = [dict(zip(("point_id", "review_id", "parent_asin", "title", "text"), r, strict=True))
            for r in rows if 120 <= len(r[4] or "") <= 1500]
    return random.Random(seed).sample(keep, n)


@app.command()
def main(n: int = typer.Option(2000), seed: int = typer.Option(11)) -> None:
    from qdrant_client import QdrantClient

    from analyst.retrieval.embed import Embedder
    from analyst.retrieval.index import passage_text

    reviews = sample_reviews(n, seed)
    llm = LLMClient(base_url=settings.ollama_base_url, api_key="ollama",
                    model=settings.ollama_model, cache=DiskCache(settings.resolved_cache_dir()))
    _, eval_questions = load_eval()
    embedder = Embedder()
    qdrant = QdrantClient(url="http://127.0.0.1:6333", timeout=120)
    con = duckdb.connect()
    # Point ids are row numbers in review_id order, as eval/retrieval_scale.py loaded them.
    con.execute(f"CREATE TABLE r AS SELECT row_number() OVER (ORDER BY review_id) - 1 AS pid, "
                f"review_id, parent_asin, title, text FROM '{SCALE}/*.parquet'")
    by_point: dict[int, tuple[str, str, str]] = {}  # filled lazily

    def passage(pid: int) -> tuple[str, str, str]:
        if pid not in by_point:
            r = con.execute("SELECT review_id, parent_asin, title, text FROM r WHERE pid = ?",
                            [pid]).fetchone()
            assert r is not None
            by_point[pid] = (r[0], r[1], passage_text(r[2], r[3]))
        return by_point[pid]

    rng = random.Random(seed)
    stats = {"reviews": n, "questions": 0, "too_generic": 0, "similar_to_eval": 0,
             "no_hard_negatives": 0}
    with OUT.open("w") as out:
        for start in range(0, n, BATCH):
            batch = reviews[start : start + BATCH]
            listing = "\n\n".join(f"{i}. {passage_text(r['title'], r['text'])[:700]}"
                                  for i, r in enumerate(batch, 1))
            reply = llm.chat([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": listing}], max_tokens=1200)
            asked = {int(m.group(1)): m.group(2).strip().strip('"')
                     for line in reply.content.splitlines() if (m := _LINE.match(line))}
            for i, r in enumerate(batch, 1):
                q = asked.get(i)
                if not q or len(q) < 10:
                    continue
                words = {w for w in tokens(q) if len(w) >= 4} - GENERIC
                if not words & tokens(passage_text(r["title"], r["text"])):
                    stats["too_generic"] += 1  # names nothing from its review
                    continue
                if any(jaccard(tokens(q), e) >= SIMILARITY_LIMIT for e in eval_questions):
                    stats["similar_to_eval"] += 1
                    continue
                hits = qdrant.query_points("scale_int8", query=embedder.dense_query(q).tolist(),
                                           limit=20).points
                hard = [int(h.id) for h in hits[2:] if int(h.id) != r["point_id"]
                        and passage(int(h.id))[1] != r["parent_asin"]][:2]
                if len(hard) < 2:
                    stats["no_hard_negatives"] += 1
                    continue
                rand = rng.randrange(1_000_000)
                out.write(json.dumps({
                    "question": q, "positive": passage_text(r["title"], r["text"]),
                    "negatives": [passage(p)[2] for p in [*hard, rand]],
                    "review_id": r["review_id"],
                }) + "\n")
                stats["questions"] += 1
            print(f"{min(start + BATCH, n)} / {n} reviews, {stats['questions']} pairs", flush=True)
    (OUT.parent / "rerank_pairs_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    app()
