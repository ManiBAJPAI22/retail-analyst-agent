"""Build eval/questions.jsonl: business questions with gold answers computed from the data.

No gold value is typed by hand. Each question carries queries, and this script
runs them against the warehouse and stores what they return:

* `gold_sql` (warehouse and combined questions): the reference query. Its
  result is the gold answer for SQL execution accuracy.
* `review_rule` (review and combined questions): a SQL condition over
  `review_facts` (warehouse class, rating, keywords) that defines which reviews
  count as relevant. Rules are transparent and auditable, but keyword rules
  miss paraphrases, so retrieval scores against them are a lower bound.
* `answer_keys`: gold-result columns whose values the final answer must state.
  For quarter and month answers, `alias_kind` lists the accepted wordings
  ("Q1", "first quarter", "December"), since a bare "1" matches almost anything.

Ranking questions use `top`: the gold query has no LIMIT and breaks ties on the
label column, so the file is identical on every build. The build fails if the
N-th and (N+1)-th rows tie on `rank_by` (the set itself would be ambiguous); ties
inside the top N switch off order checking for that question.

    uv run python -m eval.build_questions            # dev set (this file)
    uv run python -m eval.build_questions --set heldout  # eval/heldout_questions.py
"""

from __future__ import annotations

import calendar
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import typer
from rich.console import Console
from rich.table import Table

from analyst.config import settings

OUT = Path(__file__).with_name("questions.jsonl")
console = Console()
app = typer.Typer(add_completion=False, help=__doc__)

# Shared join fragments, so the gold queries stay readable.
SR = "store_returns JOIN date_dim ON sr_returned_date_sk = d_date_sk JOIN item ON sr_item_sk = i_item_sk"
SS = "store_sales JOIN date_dim ON ss_sold_date_sk = d_date_sk JOIN item ON ss_item_sk = i_item_sk"
WS = "web_sales JOIN date_dim ON ws_sold_date_sk = d_date_sk JOIN item ON ws_item_sk = i_item_sk"

W = "warehouse"
R = "reviews"
B = "both"

QUESTIONS: list[dict[str, Any]] = [
    # ---------------------------------------------------------------- warehouse
    {"id": "W01", "group": W, "question": "How many store return records (returned line items) did we have in 2001?",
     "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2001",
     "answer_keys": ["returns"]},
    {"id": "W02", "group": W, "question": "What was our total store sales revenue (net paid) in 2000?",
     "gold_sql": f"SELECT round(sum(ss_net_paid), 2) AS revenue FROM {SS} WHERE d_year = 2000",
     "answer_keys": ["revenue"]},
    {"id": "W03", "group": W, "question": "Which product category brought in the most store sales revenue (net paid) in 2001?",
     "gold_sql": f"SELECT i_category, round(sum(ss_net_paid), 2) AS revenue FROM {SS} "
                 "WHERE d_year = 2001 AND i_category IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["i_category"]},
    {"id": "W04", "group": W, "question": "What were the top 3 Electronics classes by number of store return records in 2002?",
     "gold_sql": f"SELECT i_class, count(*) AS returns FROM {SR} "
                 "WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["i_class"]},
    {"id": "W05", "group": W, "question": "In which quarter of 2001 did we see the most store return records for Electronics?",
     "gold_sql": f"SELECT d_qoy AS quarter, count(*) AS returns FROM {SR} "
                 "WHERE d_year = 2001 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "returns", "answer_keys": ["quarter"], "alias_kind": "quarter"},
    {"id": "W06", "group": W, "question": "Show our total web sales revenue (net paid) for each year from 1999 to 2002.",
     "gold_sql": f"SELECT d_year, round(sum(ws_net_paid), 2) AS revenue FROM {WS} "
                 "WHERE d_year BETWEEN 1999 AND 2002 GROUP BY 1 ORDER BY 1",
     "ordered": True, "answer_keys": ["revenue"]},
    {"id": "W07", "group": W, "question": "How many distinct customers bought something in our stores in 2002?",
     "gold_sql": "SELECT count(DISTINCT ss_customer_sk) AS customers FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk WHERE d_year = 2002",
     "answer_keys": ["customers"]},
    {"id": "W08", "group": W, "question": "Which 5 customer states generated the most web sales revenue (net paid) in 2001?",
     "gold_sql": "SELECT ca_state, round(sum(ws_net_paid), 2) AS revenue FROM web_sales "
                 "JOIN date_dim ON ws_sold_date_sk = d_date_sk "
                 "JOIN customer_address ON ws_bill_addr_sk = ca_address_sk "
                 "WHERE d_year = 2001 AND ca_state IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 5, "rank_by": "revenue", "ordered": True, "answer_keys": ["ca_state"]},
    {"id": "W09", "group": W, "question": "What was the average store return amount for Home products in 2000?",
     "gold_sql": f"SELECT round(avg(sr_return_amt), 2) AS avg_return_amt FROM {SR} "
                 "WHERE d_year = 2000 AND i_category = 'Home'",
     "answer_keys": ["avg_return_amt"]},
    {"id": "W10", "group": W, "question": "How many catalog sales line items did we have in the fourth quarter of 2001?",
     "gold_sql": "SELECT count(*) AS line_items FROM catalog_sales JOIN date_dim ON cs_sold_date_sk = d_date_sk "
                 "WHERE d_year = 2001 AND d_qoy = 4",
     "answer_keys": ["line_items"]},
    {"id": "W11", "group": W, "question": "Which promotion drove the most store sales revenue (net paid) in 2002?",
     "gold_sql": "SELECT p_promo_name, round(sum(ss_net_paid), 2) AS revenue FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk JOIN promotion ON ss_promo_sk = p_promo_sk "
                 "WHERE d_year = 2002 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["p_promo_name"]},
    {"id": "W12", "group": W, "question": "Which month of 2002 had the highest store sales revenue (net paid)?",
     "gold_sql": "SELECT d_moy AS month, round(sum(ss_net_paid), 2) AS revenue FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk WHERE d_year = 2002 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["month"], "alias_kind": "month"},
    {"id": "W13", "group": W, "question": "What was the total net loss from store returns of Electronics in 2002?",
     "gold_sql": f"SELECT round(sum(sr_net_loss), 2) AS net_loss FROM {SR} "
                 "WHERE d_year = 2002 AND i_category = 'Electronics'",
     "answer_keys": ["net_loss"]},
    {"id": "W14", "group": W, "question": "How many Electronics store return records were there in 2001, and how many in 2002?",
     "gold_sql": f"SELECT d_year, count(*) AS returns FROM {SR} "
                 "WHERE d_year IN (2001, 2002) AND i_category = 'Electronics' GROUP BY 1 ORDER BY 1",
     "ordered": True, "answer_keys": ["returns"]},
    {"id": "W15", "group": W, "question": "Which Home class had the highest total store return amount in 2001?",
     "gold_sql": f"SELECT i_class, round(sum(sr_return_amt), 2) AS return_amt FROM {SR} "
                 "WHERE d_year = 2001 AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "return_amt", "answer_keys": ["i_class"]},
    {"id": "W16", "group": W, "question": "How many different products do we carry in the Electronics category?",
     "gold_sql": "SELECT count(DISTINCT i_item_id) AS products FROM item WHERE i_category = 'Electronics'",
     "answer_keys": ["products"]},
    {"id": "W17", "group": W, "question": "What were the top 3 reasons customers gave for web returns in 2002?",
     "gold_sql": "SELECT r_reason_desc, count(*) AS returns FROM web_returns "
                 "JOIN date_dim ON wr_returned_date_sk = d_date_sk JOIN reason ON wr_reason_sk = r_reason_sk "
                 "WHERE d_year = 2002 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["r_reason_desc"]},
    {"id": "W18", "group": W, "question": "What were the top 3 reasons for store returns of Electronics in 2002?",
     "gold_sql": f"SELECT r_reason_desc, count(*) AS returns FROM {SR} JOIN reason ON sr_reason_sk = r_reason_sk "
                 "WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["r_reason_desc"]},
    {"id": "W19", "group": W, "question": "What was the average net profit per store sales line item in 2001?",
     "gold_sql": "SELECT round(avg(ss_net_profit), 2) AS avg_net_profit FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk WHERE d_year = 2001",
     "answer_keys": ["avg_net_profit"]},
    {"id": "W20", "group": W, "question": "What share of our 2002 web sales revenue (net paid) came from Electronics, as a percentage?",
     "gold_sql": "SELECT round(100.0 * sum(ws_net_paid) FILTER (WHERE i_category = 'Electronics') "
                 f"/ sum(ws_net_paid), 2) AS electronics_pct FROM {WS} WHERE d_year = 2002",
     "answer_keys": ["electronics_pct"]},
    {"id": "W21", "group": W, "question": "Customers from which state had the most store return records in 2002?",
     "gold_sql": "SELECT ca_state, count(*) AS returns FROM store_returns "
                 "JOIN date_dim ON sr_returned_date_sk = d_date_sk JOIN customer ON sr_customer_sk = c_customer_sk "
                 "JOIN customer_address ON c_current_addr_sk = ca_address_sk "
                 "WHERE d_year = 2002 AND ca_state IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "returns", "answer_keys": ["ca_state"]},
    {"id": "W22", "group": W, "question": "By what percentage did total store sales revenue (net paid) change from 2001 to 2002?",
     "gold_sql": "WITH y AS (SELECT d_year, sum(ss_net_paid) AS rev FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk WHERE d_year IN (2001, 2002) GROUP BY 1) "
                 "SELECT round(100.0 * (max(rev) FILTER (WHERE d_year = 2002) - max(rev) FILTER (WHERE d_year = 2001)) "
                 "/ max(rev) FILTER (WHERE d_year = 2001), 2) AS pct_change FROM y",
     "answer_keys": ["pct_change"]},
    {"id": "W23", "group": W, "question": "How many store returns in 2001 involved a return quantity above 50 units?",
     "gold_sql": "SELECT count(*) AS returns FROM store_returns JOIN date_dim ON sr_returned_date_sk = d_date_sk "
                 "WHERE d_year = 2001 AND sr_return_quantity > 50",
     "answer_keys": ["returns"]},
    {"id": "W24", "group": W, "question": "Which 5 Electronics products (item IDs) earned the most store sales revenue (net paid) in 2002?",
     "gold_sql": f"SELECT i_item_id, round(sum(ss_net_paid), 2) AS revenue FROM {SS} "
                 "WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 5, "rank_by": "revenue", "ordered": True, "answer_keys": ["i_item_id"]},
    {"id": "W25", "group": W, "question": "What was the store return rate for Electronics in 2002, i.e. store return records as a percentage of store sales line items?",
     "gold_sql": f"SELECT round(100.0 * (SELECT count(*) FROM {SR} WHERE d_year = 2002 AND i_category = 'Electronics') "
                 f"/ (SELECT count(*) FROM {SS} WHERE d_year = 2002 AND i_category = 'Electronics'), 2) AS return_rate_pct",
     "answer_keys": ["return_rate_pct"]},
    # ------------------------------------------------------------------ reviews
    {"id": "R01", "group": R, "question": "What do customers complain about regarding battery life in headphones and other audio products?",
     "review_rule": "tpcds_class = 'audio' AND rating <= 2 AND regexp_matches(lower(text), 'battery|charg')"},
    {"id": "R02", "group": R, "question": "What problems do customers report with TV remotes?",
     "review_rule": "tpcds_class = 'televisions' AND rating <= 2 AND regexp_matches(lower(text), 'remote')"},
    {"id": "R03", "group": R, "question": "What do customers like about how soft our bedding is?",
     "review_rule": "tpcds_class = 'bedding' AND rating >= 4 AND regexp_matches(lower(text), '\\bsoft')"},
    {"id": "R04", "group": R, "question": "Do customers complain about mattresses or toppers having a smell?",
     "review_rule": "tpcds_class = 'mattresses' AND rating <= 3 AND regexp_matches(lower(text), 'smell|odor|odour|chemical')"},
    {"id": "R05", "group": R, "question": "What do customers say about curtains fading or losing colour?",
     "review_rule": "tpcds_class = 'curtains/drapes' AND rating <= 3 AND regexp_matches(lower(text), 'fade|faded|fading|color|colour')"},
    {"id": "R06", "group": R, "question": "What do customers report about memory cards failing or losing data?",
     "review_rule": "tpcds_class = 'memory' AND rating <= 2 AND regexp_matches(lower(text), 'corrupt|fail|stopped working|died|lost')"},
    {"id": "R07", "group": R, "question": "What difficulties do customers describe when assembling furniture?",
     "review_rule": "tpcds_class = 'furniture' AND rating <= 2 AND regexp_matches(lower(text), 'assembl')"},
    {"id": "R08", "group": R, "question": "Which camera complaints mention blurry photos?",
     "review_rule": "tpcds_class = 'cameras' AND rating <= 3 AND regexp_matches(lower(text), 'blur')"},
    {"id": "R09", "group": R, "question": "Do customers complain about glassware breaking, chipping or cracking?",
     "review_rule": "tpcds_class = 'glassware' AND rating <= 2 AND regexp_matches(lower(text), 'broke|broken|chip|crack|shatter')"},
    {"id": "R10", "group": R, "question": "What installation problems do customers report with car electronics?",
     "review_rule": "tpcds_class = 'automotive' AND rating <= 2 AND regexp_matches(lower(text), 'install')"},
    {"id": "R11", "group": R, "question": "Do customers complain that rugs shed?",
     "review_rule": "tpcds_class = 'rugs' AND regexp_matches(lower(text), '\\bshed')"},
    {"id": "R12", "group": R, "question": "What do customers say about wireless network equipment dropping connections?",
     "review_rule": "tpcds_class = 'wireless' AND rating <= 2 AND regexp_matches(lower(text), 'drop|disconnect')"},
    {"id": "R13", "group": R, "question": "What do happy customers say about the sound of portable speakers?",
     "review_rule": "tpcds_class = 'portable' AND rating >= 4 AND regexp_matches(lower(text), 'sound') AND regexp_matches(lower(text), 'speaker')"},
    # --------------------------------------------------------------------- both
    {"id": "C01", "group": B, "question": "Which Electronics class had the most store return records in 2002, and what do customers complain about for that class?",
     "gold_sql": f"SELECT i_class, count(*) AS returns FROM {SR} "
                 "WHERE d_year = 2002 AND i_category = 'Electronics' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "returns", "answer_keys": ["i_class"],
     "review_rule": "tpcds_class = 'musical' AND rating <= 2",
     "note": "No reviews map to 'musical'; a correct answer says there is no review evidence for it."},
    {"id": "C02", "group": B, "question": "How many store return records for audio products did we have in 2002, and what do customers complain about with audio products?",
     "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_class = 'audio' AND i_category = 'Electronics'",
     "answer_keys": ["returns"], "review_rule": "tpcds_class = 'audio' AND rating <= 2"},
    {"id": "C03", "group": B, "question": "What was the total store return amount for bedding in 2001, and what do customers dislike about our bedding?",
     "gold_sql": f"SELECT round(sum(sr_return_amt), 2) AS return_amt FROM {SR} WHERE d_year = 2001 AND i_class = 'bedding' AND i_category = 'Home'",
     "answer_keys": ["return_amt"], "review_rule": "tpcds_class = 'bedding' AND rating <= 2"},
    {"id": "C04", "group": B, "question": "How did television store sales revenue (net paid) change between 2001 and 2002, and what do customers praise about TVs?",
     "gold_sql": f"SELECT d_year, round(sum(ss_net_paid), 2) AS revenue FROM {SS} "
                 "WHERE d_year IN (2001, 2002) AND i_class = 'televisions' AND i_category = 'Electronics' GROUP BY 1 ORDER BY 1",
     "ordered": True, "answer_keys": ["revenue"], "review_rule": "tpcds_class = 'televisions' AND rating >= 4"},
    {"id": "C05", "group": B, "question": "How many store return records for cameras did we have in 2002, and what are the main complaints about cameras?",
     "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_class = 'cameras' AND i_category = 'Electronics'",
     "answer_keys": ["returns"], "review_rule": "tpcds_class = 'cameras' AND rating <= 2"},
    {"id": "C06", "group": B, "question": "What were the top 3 store return reasons for furniture in 2002, and what do customers complain about in furniture reviews?",
     "gold_sql": f"SELECT r_reason_desc, count(*) AS returns FROM {SR} JOIN reason ON sr_reason_sk = r_reason_sk "
                 "WHERE d_year = 2002 AND i_class = 'furniture' AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["r_reason_desc"],
     "review_rule": "tpcds_class = 'furniture' AND rating <= 2"},
    {"id": "C07", "group": B, "question": "How many store return records for memory products did we have in 2001, and why are customers unhappy with memory cards?",
     "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2001 AND i_class = 'memory' AND i_category = 'Electronics'",
     "answer_keys": ["returns"], "review_rule": "tpcds_class = 'memory' AND rating <= 2"},
    {"id": "C08", "group": B, "question": "How did the number of Electronics store return records trend from 1999 to 2002, and what do customers commonly complain about in Electronics?",
     "gold_sql": f"SELECT d_year, count(*) AS returns FROM {SR} WHERE d_year BETWEEN 1999 AND 2002 "
                 "AND i_category = 'Electronics' GROUP BY 1 ORDER BY 1",
     "ordered": True, "answer_keys": ["returns"], "review_rule": "tpcds_category = 'Electronics' AND rating <= 2"},
    {"id": "C09", "group": B, "question": "What was the total store return amount for mattresses in 2002, and what complaints do mattress reviews contain?",
     "gold_sql": f"SELECT round(sum(sr_return_amt), 2) AS return_amt FROM {SR} WHERE d_year = 2002 AND i_class = 'mattresses' AND i_category = 'Home'",
     "answer_keys": ["return_amt"], "review_rule": "tpcds_class = 'mattresses' AND rating <= 2"},
    {"id": "C10", "group": B, "question": "What was our store sales revenue (net paid) for glassware in 2002, and do customers complain about breakage?",
     "gold_sql": f"SELECT round(sum(ss_net_paid), 2) AS revenue FROM {SS} WHERE d_year = 2002 AND i_class = 'glassware' AND i_category = 'Home'",
     "answer_keys": ["revenue"],
     "review_rule": "tpcds_class = 'glassware' AND rating <= 2 AND regexp_matches(lower(text), 'broke|broken|chip|crack|shatter')"},
    {"id": "C11", "group": B, "question": "How many store return records for wireless products did we have in 2002, and what connection problems do customers describe?",
     "gold_sql": f"SELECT count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_class = 'wireless' AND i_category = 'Electronics'",
     "answer_keys": ["returns"],
     "review_rule": "tpcds_class = 'wireless' AND rating <= 2 AND regexp_matches(lower(text), 'drop|disconnect|connect')"},
    {"id": "C12", "group": B, "question": "Which Home class had the most store return records in 2002, and what do unhappy customers say about it?",
     "gold_sql": f"SELECT i_class, count(*) AS returns FROM {SR} WHERE d_year = 2002 AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "returns", "answer_keys": ["i_class"],
     "review_rule": "tpcds_class = '{top_class}' AND rating <= 2",
     "note": "The review rule uses whichever class the gold query finds."},
]


ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def aliases_for(kind: str, value: Any) -> list[str]:
    """Accepted ways of stating a quarter or month: a bare "1" is too easy to match."""
    n = int(value)
    if kind == "quarter":
        return [f"Q{n}", f"quarter {n}", f"{ORDINALS[n]} quarter"]
    if kind == "month":
        return [calendar.month_name[n], f"month {n}"]
    raise ValueError(kind)


def _plain(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, datetime):
        return v.isoformat()
    return v


def build_one(con: duckdb.DuckDBPyConnection, q: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in q.items() if k not in ("top", "rank_by")}
    if sql := q.get("gold_sql"):
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = [[_plain(v) for v in r] for r in cur.fetchall()]
        if top := q.get("top"):
            i = cols.index(q["rank_by"])
            if len(rows) > top and rows[top - 1][i] == rows[top][i]:
                raise SystemExit(f"{q['id']}: tie at position {top} on {q['rank_by']}; rephrase")
            rows = rows[:top]
            # Ties inside the top N: the set is defined but their order is not.
            if any(rows[j][i] == rows[j + 1][i] for j in range(len(rows) - 1)):
                out["ties_within_top"] = True
        if not rows or all(v is None for v in rows[0]):
            raise SystemExit(f"{q['id']}: gold query returned no data")
        out["gold_result"] = {"columns": cols, "rows": rows}
        out["ordered"] = bool(q.get("ordered")) and not out.get("ties_within_top")
        keys = [cols.index(k) for k in q.get("answer_keys", [])]
        out["answer_values"] = [row[k] for row in rows for k in keys]
        if kind := q.get("alias_kind"):
            out["answer_aliases"] = [aliases_for(kind, v) for v in out["answer_values"]]
    if rule := q.get("review_rule"):
        if "{top_class}" in rule:
            rule = rule.format(top_class=out["gold_result"]["rows"][0][0])
            out["review_rule"] = rule
        ids = [r[0] for r in con.execute(
            f"SELECT review_id FROM review_facts WHERE {rule} ORDER BY review_id").fetchall()]
        out["gold_review_ids"] = ids
    return out


SETS = {"dev": OUT, "heldout": Path(__file__).with_name("heldout.jsonl")}


@app.command()
def main(
    question_set: str = typer.Option("dev", "--set", help="dev (this file) or heldout."),
) -> None:
    if question_set not in SETS:
        raise SystemExit(f"unknown set {question_set!r}; choose from {sorted(SETS)}")
    questions = QUESTIONS
    if question_set == "heldout":
        from eval.heldout_questions import QUESTIONS as questions
    out = SETS[question_set]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate question ids"
    con = duckdb.connect(str(settings.resolved_warehouse_path()), read_only=True)
    try:
        built = [build_one(con, q) for q in questions]
        revision = con.execute("SELECT any_value(revision) FROM reviews_manifest").fetchone()[0]
    finally:
        con.close()
    meta = {"built_at": datetime.now(tz=UTC).isoformat(), "reviews_revision": revision}
    with out.open("w") as f:
        for q in built:
            f.write(json.dumps({**q, "built": meta}) + "\n")

    table = Table(title=f"{len(built)} questions -> {out.name}")
    for col in ("id", "group", "gold rows", "answer values", "gold reviews"):
        table.add_column(col)
    for q in built:
        rows = len(q["gold_result"]["rows"]) if "gold_result" in q else ""
        vals = ", ".join(str(v) for v in q.get("answer_values", []))[:40]
        table.add_row(q["id"], q["group"], str(rows), vals, str(len(q.get("gold_review_ids", "")) or ""))
    console.print(table)


if __name__ == "__main__":
    app()
