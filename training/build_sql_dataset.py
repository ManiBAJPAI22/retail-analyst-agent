"""Build execution-checked text-to-SQL training pairs for the TPC-DS warehouse.

Questions come from templates over standard retail measures (units, revenue,
profit, line items, orders, returns, return amount, average price,
customers) and dimensions (category, class, year, quarter, month, state,
return reason, gender, education, weekday, item), across the store, catalog
and web channels, each with several phrasings. Every pair is kept only if:

* its SQL runs read-only and returns rows (and, for rankings, has no tie at
  the cut-off, so the reference answer is well defined);
* the join check (src/analyst/tools/sql_check.py) finds nothing;
* schema retrieval for the question returns every table the SQL uses, so the
  model is never trained to use a table it is not shown at inference time;
* it is not a copy of an evaluation question: its result differs from every
  dev and held-out gold result, and its wording is not close to any of their
  questions.

Each kept pair is written as a chat example with exactly the prompt the SQL
analyst builds at inference time (its system prompt plus the retrieved
schema), so the GPU machine needs no warehouse.

Caveat (docs/challenges.md): the measures were chosen after the held-out
failures were seen, and "orders" (count of distinct order numbers) is one
of them; the BIRD dev subset is the fully independent check.

    uv run python -m training.build_sql_dataset --n 4000
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import typer

from analyst.agents.sql_analyst import SQL_SYSTEM
from analyst.tools.schema_index import SchemaIndex
from analyst.tools.sql import SqlRunner
from analyst.tools.sql_check import _nodes, join_problems, parse

HERE = Path(__file__).parent
OUT_DIR = HERE / "data"
EVAL_FILES = [HERE.parent / "eval" / "questions.jsonl", HERE.parent / "eval" / "heldout.jsonl"]
YEARS = [1998, 1999, 2000, 2001, 2002]
SIMILARITY_LIMIT = 0.6  # token Jaccard with an eval question at or above this: dropped
VALID_SHARE = 0.05

app = typer.Typer(add_completion=False, help=__doc__)


@dataclass(frozen=True)
class Channel:
    name: str
    sales: str
    p: str  # sales column prefix
    date: str
    item: str
    order: str
    customer: str
    cdemo: str
    addr: str
    returns: str
    rp: str
    rdate: str
    ritem: str
    ramt: str
    where: tuple[str, ...]  # "in our stores", ...
    adj: str  # "store", "catalog", "web"


CHANNELS = [
    Channel("store", "store_sales", "ss", "ss_sold_date_sk", "ss_item_sk", "ss_ticket_number",
            "ss_customer_sk", "ss_cdemo_sk", "ss_addr_sk", "store_returns", "sr",
            "sr_returned_date_sk", "sr_item_sk", "sr_return_amt",
            ("in our stores", "in stores", "through the stores"), "store"),
    Channel("catalog", "catalog_sales", "cs", "cs_sold_date_sk", "cs_item_sk", "cs_order_number",
            "cs_bill_customer_sk", "cs_bill_cdemo_sk", "cs_bill_addr_sk", "catalog_returns", "cr",
            "cr_returned_date_sk", "cr_item_sk", "cr_return_amount",
            ("through the catalog", "in the catalog channel", "via catalog orders"), "catalog"),
    Channel("web", "web_sales", "ws", "ws_sold_date_sk", "ws_item_sk", "ws_order_number",
            "ws_bill_customer_sk", "ws_bill_cdemo_sk", "ws_bill_addr_sk", "web_returns", "wr",
            "wr_returned_date_sk", "wr_item_sk", "wr_return_amt",
            ("on the website", "online", "through the web store"), "web"),
]


@dataclass(frozen=True)
class Measure:
    key: str
    alias: str
    expr: Callable[[Channel], str]
    nouns: tuple[str, ...]  # "units sold", ...
    returns: bool = False


MEASURES = [
    Measure("units", "units", lambda c: f"sum({c.p}_quantity)", ("units sold", "units")),
    Measure("revenue", "revenue", lambda c: f"round(sum({c.p}_net_paid), 2)",
            ("revenue", "sales revenue", "net sales")),
    Measure("profit", "profit", lambda c: f"round(sum({c.p}_net_profit), 2)",
            ("profit", "net profit")),
    Measure("lines", "line_items", lambda c: "count(*)", ("sales line items", "items sold (line items)")),
    Measure("orders", "orders", lambda c: f"count(DISTINCT {c.order})", ("orders", "distinct orders")),
    Measure("returns", "returns", lambda c: "count(*)", ("returns", "returned items"), returns=True),
    Measure("return_amt", "return_amt", lambda c: f"round(sum({c.ramt}), 2)",
            ("return amount", "value of returns", "money refunded on returns"), returns=True),
]


@dataclass
class Pair:
    question: str
    sql: str
    template: str
    rank_n: int = 0  # > 0: ranking query whose cut-off must not tie
    rank_sql: str = ""  # the same query without LIMIT, for the tie check


class Generator:
    def __init__(self, runner: SqlRunner, rng: random.Random) -> None:
        self.rng = rng
        rows = runner.run("SELECT DISTINCT i_category, i_class FROM item WHERE i_category IS NOT NULL "
                          "AND i_class IS NOT NULL ORDER BY 1, 2", max_rows=10_000).rows
        self.classes: dict[str, list[str]] = {}
        for cat, cls in rows:
            self.classes.setdefault(cat, []).append(cls)

    # --- helpers ----------------------------------------------------------------------

    def pick(self, seq: Any) -> Any:
        return self.rng.choice(list(seq))

    def scope(self) -> tuple[str, list[str], bool]:
        """(phrase, SQL filters, needs item) for an optional category or class filter."""
        r = self.rng.random()
        if r < 0.35:
            return "", [], False
        cat = self.pick(self.classes)
        if r < 0.7:
            return self.pick([f" for {cat}", f" in the {cat} category", f" for {cat} products"]), \
                [f"i_category = '{cat}'"], True
        cls = self.pick(self.classes[cat])
        return self.pick([f" for {cls} products ({cat})", f" in the {cat} class {cls}",
                          f" for {cat} / {cls}"]), \
            [f"i_category = '{cat}'", f"i_class = '{cls}'"], True

    @staticmethod
    def source(c: Channel, m: Measure, item: bool) -> str:
        if m.returns:
            s = f"{c.returns} JOIN date_dim ON {c.rdate} = d_date_sk"
            return s + (f" JOIN item ON {c.ritem} = i_item_sk" if item else "")
        s = f"{c.sales} JOIN date_dim ON {c.date} = d_date_sk"
        return s + (f" JOIN item ON {c.item} = i_item_sk" if item else "")

    # --- templates --------------------------------------------------------------------

    def total(self) -> Pair:
        c, m, y = self.pick(CHANNELS), self.pick(MEASURES), self.pick(YEARS)
        phrase, filters, item = self.scope()
        noun, where = self.pick(m.nouns), self.pick(c.where)
        q = self.pick([
            f"What was the total {noun} {where} in {y}{phrase}?",
            f"How much {c.adj} {noun} did we have in {y}{phrase}?",
            f"Give me {c.adj} {noun} for {y}{phrase}.",
        ]) if m.key not in ("units", "lines", "orders", "returns") else self.pick([
            f"How many {noun} were there {where} in {y}{phrase}?",
            f"Count the {c.adj} {noun} in {y}{phrase}.",
            f"What was the number of {c.adj} {noun} in {y}{phrase}?",
        ])
        sql = (f"SELECT {m.expr(c)} AS {m.alias} FROM {self.source(c, m, item)} "
               f"WHERE {' AND '.join([f'd_year = {y}', *filters])}")
        return Pair(q, sql, f"total/{m.key}")

    def ranking(self) -> Pair:
        c, m, y = self.pick(CHANNELS), self.pick(MEASURES), self.pick(YEARS)
        noun, where = self.pick(m.nouns), self.pick(c.where)
        dims = ["category", "class", "quarter", "month", "weekday", "state", "education", "item"]
        if m.returns:
            dims.append("reason")
        dim = self.pick(dims)
        joins, filters, item = [], [f"d_year = {y}"], False
        cat = self.pick(self.classes)
        if dim == "category":
            col, label, plural, n = "i_category", "category", "categories", self.pick([1, 3])
            item, filters = True, [*filters, "i_category IS NOT NULL"]
        elif dim == "class":
            col, label, plural, n = "i_class", f"{cat} class", f"{cat} classes", self.pick([1, 3, 5])
            item, filters = True, [*filters, f"i_category = '{cat}'"]
        elif dim == "quarter":
            col, label, plural, n = "d_qoy AS quarter", "quarter", "quarters", 1
        elif dim == "month":
            col, label, plural, n = "d_moy AS month", "month", "months", 1
        elif dim == "weekday":
            col, label, plural, n = "d_day_name", "day of the week", "days of the week", 1
        elif dim == "state":
            addr = f"{c.rp}_addr_sk" if m.returns and c.name == "store" else (
                f"{c.rp}_refunded_addr_sk" if m.returns else c.addr)
            joins = [f"JOIN customer_address ON {addr} = ca_address_sk"]
            col, label, plural, n = "ca_state", "state", "states", self.pick([1, 3, 5])
            filters = [*filters, "ca_state IS NOT NULL"]
        elif dim == "education":
            cdemo = f"{c.rp}_cdemo_sk" if m.returns and c.name == "store" else (
                f"{c.rp}_refunded_cdemo_sk" if m.returns else c.cdemo)
            joins = [f"JOIN customer_demographics ON {cdemo} = cd_demo_sk"]
            col, label, plural, n = "cd_education_status", "education level", "education levels", 1
        elif dim == "reason":
            joins = [f"JOIN reason ON {c.rp}_reason_sk = r_reason_sk"]
            col, label, plural, n = "r_reason_desc", "return reason", "return reasons", self.pick([1, 3])
        else:  # item
            col, label, plural, n = "i_item_id", f"{cat} item (item ID)", f"{cat} items (item IDs)", 5
            item, filters = True, [*filters, f"i_category = '{cat}'"]
        top = (f"Which {label} had the most {noun} {where} in {y}?" if n == 1 else
               f"Which {n} {plural} had the most {noun} {where} in {y}?")
        alt = (f"In {y}, what was the top {label} by {c.adj} {noun}?" if n == 1 else
               f"List the top {n} {plural} by {c.adj} {noun} in {y}.")
        q = self.pick([top, alt])
        base = (f"SELECT {col}, {m.expr(c)} AS {m.alias} FROM {self.source(c, m, item)} "
                f"{' '.join(joins)} WHERE {' AND '.join(filters)} GROUP BY 1 ORDER BY 2 DESC, 1")
        base = re.sub(r"\s+", " ", base)
        return Pair(q, f"{base} LIMIT {n}", f"rank/{dim}/{m.key}", rank_n=n, rank_sql=base)

    def change(self) -> Pair:
        c = self.pick(CHANNELS)
        m = self.pick([x for x in MEASURES if x.key in ("revenue", "units", "returns", "profit")])
        y1 = self.pick(YEARS[:-1])
        y2 = self.pick([y for y in YEARS if y > y1])
        phrase, filters, item = self.scope()
        noun = self.pick(m.nouns)
        q = self.pick([
            f"By what percentage did {c.adj} {noun} change from {y1} to {y2}{phrase}?",
            f"What was the percent change in {c.adj} {noun} between {y1} and {y2}{phrase}?",
        ])
        cond = " AND ".join([f"d_year IN ({y1}, {y2})", *filters])
        raw = m.expr(c).replace("round(", "").replace(", 2)", "")
        sql = (f"WITH y AS (SELECT d_year, {raw} AS v FROM {self.source(c, m, item)} WHERE {cond} "
               f"GROUP BY 1) SELECT round(100.0 * ((SELECT v FROM y WHERE d_year = {y2}) - "
               f"(SELECT v FROM y WHERE d_year = {y1})) / (SELECT v FROM y WHERE d_year = {y1}), 2) "
               "AS pct_change")
        return Pair(q, sql, f"change/{m.key}")

    def share(self) -> Pair:
        c, y = self.pick(CHANNELS), self.pick(YEARS)
        m = self.pick([x for x in MEASURES if x.key in ("revenue", "units")])
        cat = self.pick(self.classes)
        noun = self.pick(m.nouns)
        q = self.pick([f"What share of {y} {c.adj} {noun}, in percent, came from {cat}?",
                       f"What percentage of {c.adj} {noun} in {y} was {cat}?"])
        raw = m.expr(c).replace("round(", "").replace(", 2)", "")
        inner = raw.replace(f"sum({c.p}_", f"sum(CASE WHEN i_category = '{cat}' THEN {c.p}_") \
            .replace(")", " END)", 1)
        sql = (f"SELECT round(100.0 * {inner} / {raw}, 2) AS pct FROM {self.source(c, m, True)} "
               f"WHERE d_year = {y}")
        return Pair(q, sql, f"share/{m.key}")

    def trend(self) -> Pair:
        c, m = self.pick(CHANNELS), self.pick(MEASURES)
        y1 = self.pick(YEARS[:3])
        y2 = self.pick([y for y in YEARS if y > y1])
        phrase, filters, item = self.scope()
        noun = self.pick(m.nouns)
        q = self.pick([f"Show {c.adj} {noun} for each year from {y1} to {y2}{phrase}.",
                       f"How did {c.adj} {noun} develop year by year from {y1} to {y2}{phrase}?"])
        cond = " AND ".join([f"d_year BETWEEN {y1} AND {y2}", *filters])
        sql = (f"SELECT d_year, {m.expr(c)} AS {m.alias} FROM {self.source(c, m, item)} "
               f"WHERE {cond} GROUP BY 1 ORDER BY 1")
        return Pair(q, sql, f"trend/{m.key}")

    def avg_price(self) -> Pair:
        c, y = self.pick(CHANNELS), self.pick(YEARS)
        phrase, filters, _ = self.scope()
        phrase = phrase or f" for {self.pick(self.classes)}"
        if not filters:
            filters = [f"i_category = '{phrase.split(' for ')[-1]}'"]
        q = self.pick([f"What was the average {c.adj} selling price per unit in {y}{phrase}?",
                       f"What did a unit sell for on average {self.pick(c.where)} in {y}{phrase}?"])
        sql = (f"SELECT round(avg({c.p}_sales_price), 2) AS avg_price FROM {c.sales} "
               f"JOIN date_dim ON {c.date} = d_date_sk JOIN item ON {c.item} = i_item_sk "
               f"WHERE {' AND '.join([f'd_year = {y}', *filters])}")
        return Pair(q, sql, "avg_price")

    def customers(self) -> Pair:
        c, y = self.pick(CHANNELS), self.pick(YEARS)
        q = self.pick([f"How many different customers bought {self.pick(c.where)} in {y}?",
                       f"How many distinct {c.adj} customers did we have in {y}?"])
        sql = (f"SELECT count(DISTINCT {c.customer}) AS customers FROM {c.sales} "
               f"JOIN date_dim ON {c.date} = d_date_sk WHERE d_year = {y}")
        return Pair(q, sql, "customers")

    def return_rate(self) -> Pair:
        c, y, cat = self.pick(CHANNELS), self.pick(YEARS), self.pick(self.classes)
        q = self.pick([f"What was the {c.adj} return rate for {cat} in {y}, as returns per 100 "
                       "sales line items?",
                       f"For {cat} in {y}, how many {c.adj} returns were there per 100 "
                       f"{c.adj} sales line items?"])
        sql = (f"SELECT round(100.0 * (SELECT count(*) FROM {self.source(c, MEASURES[5], True)} "
               f"WHERE d_year = {y} AND i_category = '{cat}') / (SELECT count(*) FROM "
               f"{self.source(c, MEASURES[0], True)} WHERE d_year = {y} AND i_category = '{cat}'), 2) "
               "AS return_rate")
        return Pair(q, sql, "return_rate")

    def channels(self) -> Pair:
        y = self.pick(YEARS)
        m = self.pick([x for x in MEASURES if x.key in ("revenue", "units", "profit")])
        noun = self.pick(m.nouns)
        parts = [f"SELECT '{c.adj}' AS channel, {m.expr(c)} AS {m.alias} FROM {c.sales} "
                 f"JOIN date_dim ON {c.date} = d_date_sk WHERE d_year = {y}" for c in CHANNELS]
        q = self.pick([f"Which sales channel (store, catalog or web) had the most {noun} in {y}?",
                       f"Compare {noun} across the store, catalog and web channels in {y}."])
        base = f"SELECT * FROM ({' UNION ALL '.join(parts)}) ORDER BY 2 DESC, 1"
        if q.startswith("Which"):
            return Pair(q, f"{base} LIMIT 1", f"channels/{m.key}", rank_n=1, rank_sql=base)
        return Pair(q, base, f"channels/{m.key}")

    def draw(self) -> Pair:
        weights = [(self.total, 25), (self.ranking, 35), (self.change, 8), (self.share, 5),
                   (self.trend, 10), (self.avg_price, 5), (self.customers, 4),
                   (self.return_rate, 4), (self.channels, 4)]
        fns, w = zip(*weights, strict=True)
        return self.rng.choices(fns, weights=w)[0]()


# --- checks -------------------------------------------------------------------------------


def norm_result(rows: list[list[Any]]) -> tuple[tuple[str, ...], ...]:
    def v(x: Any) -> str:
        if isinstance(x, float | Decimal):
            return f"{float(x):.2f}"
        return str(x)
    return tuple(tuple(v(x) for x in row) for row in rows)


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "of", "in", "for", "did", "we", "what", "was", "were", "how", "many",
         "which", "our", "to", "and", "had", "by", "much", "there", "is", "it"}


def tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def tables_in(sql: str) -> set[str]:
    ast = parse(sql)
    if ast is None:
        return set()
    return {n["table_name"].lower() for n in _nodes(ast) if n.get("type") == "BASE_TABLE"
            and n["table_name"].lower() != "y"}


def load_eval() -> tuple[set[tuple[tuple[str, ...], ...]], list[set[str]]]:
    results, questions = set(), []
    for path in EVAL_FILES:
        for line in path.read_text().splitlines():
            q = json.loads(line)
            questions.append(tokens(q["question"]))
            if gold := q.get("gold_result"):
                results.add(norm_result(gold["rows"]))
    return results, questions


@app.command()
def main(
    n: int = typer.Option(4000, help="Candidate questions to generate."),
    seed: int = typer.Option(7, help="Random seed (the output is identical for a seed)."),
) -> None:
    rng = random.Random(seed)
    runner = SqlRunner()
    schema = SchemaIndex(runner)
    gen = Generator(runner, rng)
    eval_results, eval_questions = load_eval()
    dropped: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    seen_sql: set[str] = set()
    for _ in range(n):
        p = gen.draw()
        if p.sql in seen_sql:
            dropped["duplicate"] += 1
            continue
        seen_sql.add(p.sql)
        if join_problems(p.sql, schema.prefixes):
            dropped["join_check"] += 1
            continue
        res = runner.run(p.sql, max_rows=200)
        if not res.ok or not res.rows or all(v is None for v in res.rows[0]):
            dropped["no_result" if res.ok else "error"] += 1
            continue
        if p.rank_n:
            full = runner.run(p.rank_sql, max_rows=p.rank_n + 1)
            if len(full.rows) > p.rank_n and full.rows[p.rank_n - 1][-1] == full.rows[p.rank_n][-1]:
                dropped["tie_at_cutoff"] += 1
                continue
        if norm_result(res.rows) in eval_results:
            dropped["same_result_as_eval"] += 1
            continue
        qt = tokens(p.question)
        if any(jaccard(qt, e) >= SIMILARITY_LIMIT for e in eval_questions):
            dropped["similar_to_eval"] += 1
            continue
        ctx = schema.retrieve(p.question)
        if not tables_in(p.sql) <= set(ctx.tables):
            dropped["schema_retrieval_miss"] += 1
            continue
        pid = hashlib.sha256(p.sql.encode()).hexdigest()[:12]
        kept.append({
            "id": f"tpcds-{pid}", "template": p.template, "question": p.question, "sql": p.sql,
            "split": "valid" if rng.random() < VALID_SHARE else "train",
            "messages": [
                {"role": "system", "content": SQL_SYSTEM.format(schema=ctx.text)},
                {"role": "user", "content": p.question},
                {"role": "assistant", "content": f"```sql\n{p.sql}\n```"},
            ],
        })
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "tpcds_sft.jsonl"
    with out.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    stats = {
        "seed": seed, "candidates": n, "kept": len(kept),
        "train": sum(r["split"] == "train" for r in kept),
        "valid": sum(r["split"] == "valid" for r in kept),
        "dropped": dict(dropped.most_common()),
        "templates": dict(Counter(r["template"].split("/")[0] for r in kept).most_common()),
    }
    (OUT_DIR / "tpcds_sft_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    app()
