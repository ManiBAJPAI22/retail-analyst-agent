"""Build eval/conversations.jsonl: multi-turn conversations with computed gold answers.

Each conversation has an opening question and one or two follow-ups that only
make sense in context ("And in 2001?"). Every turn's gold query answers what the
turn means in context; `resolved` writes that meaning out for readers. Gold
values are computed from the data, as in build_questions.py.

The conversations were written after the memory component, by the same author;
they test whether follow-ups are resolved, not how the agents answer
(the agents are measured on eval/questions.jsonl).

    uv run python -m eval.build_conversations
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import typer
from rich.console import Console

from analyst.config import settings
from eval.build_questions import SR, B, R, W, build_one

OUT = Path(__file__).with_name("conversations.jsonl")
console = Console()
app = typer.Typer(add_completion=False, help=__doc__)

CONVERSATIONS: list[dict[str, Any]] = [
    {"id": "M01", "turns": [
        {"group": W, "question": "How many Electronics store return records were there in 2002?",
         "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_category = 'Electronics'",
         "answer_keys": ["returns"]},
        {"group": W, "question": "And in 2001?",
         "resolved": "How many Electronics store return records were there in 2001?",
         "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2001 AND i_category = 'Electronics'",
         "answer_keys": ["returns"]},
        {"group": W, "question": "What about Home?",
         "resolved": "How many Home store return records were there in 2001?",
         "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2001 AND i_category = 'Home'",
         "answer_keys": ["returns"]},
    ]},
    {"id": "M02", "turns": [
        {"group": W, "question": "Which 5 customer states generated the most web sales revenue (net paid) in 2001?",
         "gold_sql": "SELECT ca_state, round(sum(ws_net_paid), 2) AS revenue FROM web_sales "
                     "JOIN date_dim ON ws_sold_date_sk = d_date_sk JOIN customer_address ON ws_bill_addr_sk = ca_address_sk "
                     "WHERE d_year = 2001 AND ca_state IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
         "top": 5, "rank_by": "revenue", "ordered": True, "answer_keys": ["ca_state"]},
        {"group": W, "question": "And in 2002?",
         "resolved": "Which 5 customer states generated the most web sales revenue (net paid) in 2002?",
         "gold_sql": "SELECT ca_state, round(sum(ws_net_paid), 2) AS revenue FROM web_sales "
                     "JOIN date_dim ON ws_sold_date_sk = d_date_sk JOIN customer_address ON ws_bill_addr_sk = ca_address_sk "
                     "WHERE d_year = 2002 AND ca_state IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
         "top": 5, "rank_by": "revenue", "ordered": True, "answer_keys": ["ca_state"]},
    ]},
    {"id": "M03", "turns": [
        {"group": W, "question": "What was the total store return amount for bedding in 2001?",
         "gold_sql": f"SELECT round(sum(sr_return_amt), 2) AS return_amt FROM {SR} WHERE d_year = 2001 AND i_class = 'bedding' AND i_category = 'Home'",
         "answer_keys": ["return_amt"]},
        {"group": W, "question": "And for mattresses?",
         "resolved": "What was the total store return amount for mattresses in 2001?",
         "gold_sql": f"SELECT round(sum(sr_return_amt), 2) AS return_amt FROM {SR} WHERE d_year = 2001 AND i_class = 'mattresses' AND i_category = 'Home'",
         "answer_keys": ["return_amt"]},
    ]},
    {"id": "M04", "turns": [
        {"group": R, "question": "What problems do customers report with TV remotes?",
         "review_rule": "tpcds_class = 'televisions' AND rating <= 2 AND regexp_matches(lower(text), 'remote')"},
        {"group": R, "question": "And with headphone batteries?",
         "resolved": "What problems do customers report with headphone batteries?",
         "review_rule": "tpcds_class = 'audio' AND rating <= 2 AND regexp_matches(lower(text), 'battery|charg')"},
    ]},
    {"id": "M05", "turns": [
        {"group": W, "question": "Which Electronics class had the most store return records in 2002?",
         "gold_sql": f"SELECT i_class, count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
         "top": 1, "rank_by": "returns", "answer_keys": ["i_class"]},
        {"group": W, "question": "How many return records did it have in 2001?",
         "resolved": "How many store return records did the musical class (Electronics) have in 2001?",
         "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2001 AND i_class = 'musical' AND i_category = 'Electronics'",
         "answer_keys": ["returns"]},
    ]},
    {"id": "M06", "turns": [
        {"group": W, "question": "What was our total store sales revenue (net paid) in 2000?",
         "gold_sql": "SELECT round(sum(ss_net_paid), 2) AS revenue FROM store_sales JOIN date_dim ON ss_sold_date_sk = d_date_sk WHERE d_year = 2000",
         "answer_keys": ["revenue"]},
        {"group": W, "question": "How about web sales?",
         "resolved": "What was our total web sales revenue (net paid) in 2000?",
         "gold_sql": "SELECT round(sum(ws_net_paid), 2) AS revenue FROM web_sales JOIN date_dim ON ws_sold_date_sk = d_date_sk WHERE d_year = 2000",
         "answer_keys": ["revenue"]},
    ]},
    {"id": "M07", "turns": [
        {"group": W, "question": "What were the top 3 reasons for store returns of Electronics in 2002?",
         "gold_sql": f"SELECT r_reason_desc, count(*) AS returns FROM {SR} JOIN reason ON sr_reason_sk = r_reason_sk "
                     "WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
         "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["r_reason_desc"]},
        {"group": W, "question": "And for Home?",
         "resolved": "What were the top 3 reasons for store returns of Home in 2002?",
         "gold_sql": f"SELECT r_reason_desc, count(*) AS returns FROM {SR} JOIN reason ON sr_reason_sk = r_reason_sk "
                     "WHERE d_year = 2002 AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
         "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["r_reason_desc"]},
    ]},
    {"id": "M08", "turns": [
        {"group": B, "question": "How many store return records for cameras did we have in 2002, and what do customers complain about?",
         "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_class = 'cameras' AND i_category = 'Electronics'",
         "answer_keys": ["returns"], "review_rule": "tpcds_class = 'cameras' AND rating <= 2"},
        {"group": B, "question": "Same for televisions?",
         "resolved": "How many store return records for televisions did we have in 2002, and what do customers complain about?",
         "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_class = 'televisions' AND i_category = 'Electronics'",
         "answer_keys": ["returns"], "review_rule": "tpcds_class = 'televisions' AND rating <= 2"},
    ]},
]


@app.command()
def main() -> None:
    con = duckdb.connect(str(settings.resolved_warehouse_path()), read_only=True)
    try:
        built = []
        for conv in CONVERSATIONS:
            turns = []
            for i, t in enumerate(conv["turns"], 1):
                turn = build_one(con, {**t, "id": f"{conv['id']}.{i}"})
                turns.append(turn)
            built.append({"id": conv["id"], "turns": turns})
    finally:
        con.close()
    with OUT.open("w") as f:
        for c in built:
            f.write(json.dumps(c) + "\n")
    n = sum(len(c["turns"]) for c in built)
    console.print(f"{len(built)} conversations, {n} turns ({n - len(built)} follow-ups) -> {OUT.name}")
    for c in built:
        for t in c["turns"]:
            vals = ", ".join(str(v) for v in t.get("answer_values", []))[:50]
            print(f"  {t['id']:6} {t['group']:9} gold={vals} reviews={len(t.get('gold_review_ids', [])) or ''}")


if __name__ == "__main__":
    app()
