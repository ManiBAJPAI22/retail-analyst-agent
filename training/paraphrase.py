"""Add reworded questions to the TPC-DS training pairs, with a hosted model.

Template questions are stiff ("Which return reason had the most value of
returns in stores in 2002?"). A hosted model rewrites them in batches into
the way people ask; each rewrite gets the original pair's SQL. A rewrite is
kept only if it still names every value the SQL filters on (years, top-N,
category and class names) and the channel, and passes the builder's own
checks (not close to an evaluation question; schema retrieval returns every
table the SQL uses). It inherits the original's train/valid split, so no
validation question leaks into training through a rewrite.

Uses `openai/gpt-oss-20b` on Groq: its free quota is separate from the
large model's, which the hosted baseline needs. Responses are cached, so a
run stopped by the daily quota resumes where it stopped.

    uv run python -m training.paraphrase
"""

from __future__ import annotations

import json
import re
from typing import Any

import typer

from analyst.agents.sql_analyst import SQL_SYSTEM
from analyst.config import settings
from analyst.llm.client import DiskCache, LLMClient, QuotaExhausted, RateLimiter
from analyst.tools.schema_index import SchemaIndex
from analyst.tools.sql import SqlRunner
from training.build_sql_dataset import (
    OUT_DIR,
    SIMILARITY_LIMIT,
    jaccard,
    load_eval,
    tables_in,
    tokens,
)

MODEL = "openai/gpt-oss-20b"
BATCH = 25
SYSTEM = """\
Rewrite each numbered question about a retailer's sales data the way a
business user would naturally ask it. Keep the meaning exactly: the same
measure, channel (store, catalog or web/online), years, numbers, categories
and classes, spelled the same. Every rewrite must use different wording
and sentence structure from the original; do not add or drop conditions. \
Write numbers as digits. Reply with the same numbering, \
one rewritten question per line,
and nothing else.
"""
CHANNEL_WORDS = {
    "store": re.compile(r"\bstores?\b|\bin-store\b|\bshops?\b", re.I),
    "catalog": re.compile(r"\bcatalog(ue)?s?\b", re.I),
    "web": re.compile(r"\bweb\b|\bonline\b|\bwebsite\b|\binternet\b", re.I),
}
# The measure must survive the rewrite: result column alias -> words that name it.
MEASURE_WORDS = {
    "units": re.compile(r"\bunits?\b|\bquantit", re.I),
    "revenue": re.compile(r"revenue|\bsales\b|income|earn|brought in|took in", re.I),
    "profit": re.compile(r"profit", re.I),
    "orders": re.compile(r"\borders?\b", re.I),
    "returns": re.compile(r"\breturn", re.I),
    "return_amt": re.compile(r"\breturn|refund", re.I),
    "line_items": re.compile(r"line|\bitems?\b", re.I),
    "customers": re.compile(r"customer|buyer|shopper", re.I),
    "avg_price": re.compile(r"price|average|sell for", re.I),
}
_ALIAS = re.compile(r"\bAS (\w+)\b")
_LITERAL = re.compile(r"'([^']+)'")
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}
_NUMBER = re.compile(r"\b\d+\b")
_LINE = re.compile(r"^\s*(\d+)[.)]\s*(.+?)\s*$")

app = typer.Typer(add_completion=False, help=__doc__)


def channel_of(sql: str) -> str | None:
    found = [name for name in ("store", "catalog", "web")
             if f"{name}_sales" in sql or f"{name}_returns" in sql]
    return found[0] if len(found) == 1 else None


def keeps_meaning(original: str, rewrite: str, sql: str) -> bool:
    """The rewrite still names every filter value, number and the channel."""
    low = rewrite.lower()
    literals = [v for v in _LITERAL.findall(sql) if v.lower() not in ("store", "catalog", "web")]
    if any(v.lower() not in low for v in literals):
        return False
    said = set(_NUMBER.findall(rewrite)) | {
        str(i) for w, i in NUMBER_WORDS.items() if re.search(rf"\b{w}\b", low)}
    if any(n not in said for n in _NUMBER.findall(original)):
        return False
    aliases = [a for a in _ALIAS.findall(sql) if a in MEASURE_WORDS]
    if aliases and not MEASURE_WORDS[aliases[-1]].search(rewrite):
        return False
    ch = channel_of(sql)
    return ch is None or bool(CHANNEL_WORDS[ch].search(rewrite))


def parse_batch(text: str, n: int) -> dict[int, str]:
    out = {}
    for line in text.splitlines():
        if (m := _LINE.match(line)) and 1 <= int(m.group(1)) <= n:
            out[int(m.group(1))] = m.group(2).strip().strip('"')
    return out


@app.command()
def main(limit: int = typer.Option(0, help="Only the first N pairs (0: all).")) -> None:
    src = OUT_DIR / "tpcds_sft.jsonl"
    pairs = [json.loads(line) for line in src.read_text().splitlines()]
    if limit:
        pairs = pairs[:limit]
    llm = LLMClient(base_url=settings.groq_base_url, api_key=settings.groq_api_key or "",
                    model=MODEL, cache=DiskCache(settings.resolved_cache_dir()),
                    limiter=RateLimiter(4))  # 8,000 tokens a minute at ~1,500 a batch
    schema = SchemaIndex(SqlRunner())
    _, eval_questions = load_eval()
    added: list[dict[str, Any]] = []
    stats = {"requests": 0, "returned": 0, "kept": 0, "changed_meaning": 0,
             "similar_to_eval": 0, "schema_retrieval_miss": 0, "unchanged": 0}
    stopped = None
    for start in range(0, len(pairs), BATCH):
        batch = pairs[start : start + BATCH]
        listing = "\n".join(f"{i}. {p['question']}" for i, p in enumerate(batch, 1))
        try:
            reply = llm.chat([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": listing}],
                             max_tokens=4096, reasoning_effort="low")
        except QuotaExhausted as e:
            stopped = f"stopped at pair {start} of {len(pairs)}: {e}"
            break
        stats["requests"] += 1
        rewrites = parse_batch(reply.content, len(batch))
        stats["returned"] += len(rewrites)
        for i, p in enumerate(batch, 1):
            q = rewrites.get(i)
            if not q:
                continue
            if q.strip().lower() == p["question"].strip().lower():
                stats["unchanged"] += 1
            elif not keeps_meaning(p["question"], q, p["sql"]):
                stats["changed_meaning"] += 1
            elif any(jaccard(tokens(q), e) >= SIMILARITY_LIMIT for e in eval_questions):
                stats["similar_to_eval"] += 1
            elif not tables_in(p["sql"]) <= set((ctx := schema.retrieve(q)).tables):
                stats["schema_retrieval_miss"] += 1
            else:
                stats["kept"] += 1
                added.append({**p, "id": p["id"] + "-p", "question": q, "paraphrase_of": p["id"],
                              "messages": [
                                  {"role": "system", "content": SQL_SYSTEM.format(schema=ctx.text)},
                                  {"role": "user", "content": q},
                                  p["messages"][2],
                              ]})
    out = OUT_DIR / "tpcds_sft_para.jsonl"
    with out.open("w") as f:
        for r in pairs + added:
            f.write(json.dumps(r) + "\n")
    summary = {**stats, "model": MODEL, "pairs": len(pairs),
               "total_examples": len(pairs) + len(added), "stopped": stopped}
    (OUT_DIR / "tpcds_sft_para_stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if stopped:
        print("Quota reached: rerun later; answered batches replay from the cache.")


if __name__ == "__main__":
    app()
