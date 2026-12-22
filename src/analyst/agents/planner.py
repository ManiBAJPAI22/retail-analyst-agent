"""Planner: decide which parts of the system a question needs.

The model returns a small JSON plan: is there a data part (answered with SQL),
is there a reviews part (answered by searching reviews), and how to filter the
review search (category, class, rating). The plan is then checked in code:

* category and class must be values that exist in the warehouse, else dropped;
* product classes named in the question fill the class filter if the model left
  it empty (the same value linking the SQL analyst uses);
* if the JSON cannot be parsed, a keyword fallback decides, and the plan is
  marked `fallback` so evaluations can count it.

A combined question can depend on its data part ("which class had the most
returns, and what do customers say about it?"): `review_class_from_sql` asks
the graph to search reviews for whichever class the SQL result names.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from analyst.llm.client import ChatResult, LLMClient

PLAN_SYSTEM = """\
You plan how to answer a retail analytics question. Two sources exist:
- a sales warehouse (sales, returns, revenue, counts, dates, states, reasons);
- customer reviews (what customers say, complain about or praise).
Do not write SQL. Return only a JSON object with these fields:
  needs_sql: true if the question asks for figures from the warehouse
  needs_reviews: true if it asks what customers say
  review_query: a few search words for the review part, or null
  tpcds_class: one of the product classes below, or null
  min_rating: 4 if it asks for praise, else null
  max_rating: 2 if it asks for complaints or problems, else null
  review_class_from_sql: true only if the reviews must be about a class the
    data part has to find first (e.g. "which class ... and what do customers say")

Product classes: {classes}

Example: "How many cameras were sold in 2001, and do buyers praise the zoom?"
{{"needs_sql": true, "needs_reviews": true, "review_query": "zoom praise",
 "tpcds_class": "cameras", "min_rating": 4, "max_rating": null,
 "review_class_from_sql": false}}

Example: "Which Home class sold the most in 1999, and what do unhappy customers say about it?"
{{"needs_sql": true, "needs_reviews": true, "review_query": "problems complaints",
 "tpcds_class": null, "min_rating": null, "max_rating": 2,
 "review_class_from_sql": true}}
"""

DATA_WORDS = re.compile(
    r"\b(how many|how much|total|revenue|count|number of|percentage|share|average|"
    r"top \d|most|highest|trend|change|returned|returns? records?|\d{4})\b", re.I)
REVIEW_WORDS = re.compile(
    r"\b(customers? (say|complain|report|describe|like|dislike|praise)|complain\w*|"
    r"reviews?|praise|unhappy|happy customers|what do .* say)\b", re.I)
_JSON = re.compile(r"\{.*\}", re.S)
# Start of a clause about what customers say: an "and" that opens a question
# ("..., and what do customers say ...") whose clause mentions customers or reviews.
# Requiring a question word keeps "between 2001 and 2002" intact.
_REVIEW_CLAUSE = re.compile(
    r",?\s+and\s+(?=(what|why|how|do|does|did|are|is|which|whether)\b[^?]*\b"
    r"(customers?|buyers?|reviews?|reviewers?|complain\w*|praise\w*|dislike|like|"
    r"say|says|said|describe)\b)",
    re.I,
)
_SQLISH = re.compile(r"\b(select|from|where|group by)\b.*\b(from|by)\b", re.I | re.S)


@dataclass
class Plan:
    needs_sql: bool
    sql_question: str | None
    needs_reviews: bool
    review_query: str | None
    tpcds_category: str | None = None
    tpcds_class: str | None = None
    min_rating: float | None = None
    max_rating: float | None = None
    review_class_from_sql: bool = False
    fallback: bool = False  # True if the model's JSON could not be used

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_plan_json(text: str) -> dict[str, Any] | None:
    m = _JSON.search(text)
    if not m:
        return None
    raw = re.sub(r"//[^\n]*", "", m.group(0))  # models sometimes copy the comments
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _num(v: Any) -> float | None:
    try:
        return float(v) if v is not None and v != "" else None
    except (TypeError, ValueError):
        return None


def data_part(question: str) -> str:
    """The figures part of a combined question, for the SQL analyst.

    "How many audio items were returned in 2002, and what do customers complain
    about?" -> "How many audio items were returned in 2002?". Given the whole
    question, the analyst tried to answer the review part in SQL (grouping by
    return reason), which broke the counts. If no review clause is found, the
    whole question is returned unchanged.
    """
    m = _REVIEW_CLAUSE.search(question)
    if not m or m.start() < 10:
        return question
    return question[: m.start()].rstrip(" ,;") + "?"


def fallback_plan(question: str) -> Plan:
    needs_reviews = bool(REVIEW_WORDS.search(question))
    needs_sql = bool(DATA_WORDS.search(question)) or not needs_reviews
    complaint = re.search(r"complain|problem|unhappy|dislike|fail|break|issue", question, re.I)
    praise = re.search(r"praise|like|happy|love", question, re.I) and not complaint
    return Plan(
        needs_sql=needs_sql,
        sql_question=question if needs_sql else None,
        needs_reviews=needs_reviews,
        review_query=question if needs_reviews else None,
        max_rating=2 if complaint else None,
        min_rating=4 if praise else None,
        fallback=True,
    )


class Planner:
    def __init__(self, llm: LLMClient, item_values: list[tuple[str, str]]) -> None:
        self.llm = llm
        self.item_values = item_values  # (category, class) pairs in the warehouse
        self.categories = {"Electronics", "Home"}
        self.classes = {
            cls: cat for cat, cls in item_values if cat in self.categories
        }

    def plan(self, question: str, linked_classes: list[str]) -> tuple[Plan, ChatResult]:
        classes = ", ".join(sorted(self.classes))
        reply = self.llm.chat(
            [
                {"role": "system", "content": PLAN_SYSTEM.format(classes=classes)},
                {"role": "user", "content": question},
            ],
            max_tokens=400,
        )
        data = parse_plan_json(reply.content)
        plan = self._from_json(question, data) if data else fallback_plan(question)
        return self._check(plan, linked_classes), reply

    def _from_json(self, question: str, d: dict[str, Any]) -> Plan:
        needs_sql = bool(d.get("needs_sql"))
        needs_reviews = bool(d.get("needs_reviews"))
        if not needs_sql and not needs_reviews:
            return fallback_plan(question)
        query = d.get("review_query")
        if not isinstance(query, str) or not query.strip() or _SQLISH.search(query):
            query = question
        min_r, max_r = _num(d.get("min_rating")), _num(d.get("max_rating"))
        return Plan(
            # The SQL analyst always gets the original question: small models asked to
            # restate the data part tend to write (invented) SQL instead.
            needs_sql=needs_sql,
            sql_question=question if needs_sql else None,
            needs_reviews=needs_reviews,
            review_query=query if needs_reviews else None,
            tpcds_category=d.get("tpcds_category"),
            tpcds_class=d.get("tpcds_class"),
            # Keep only rating filters that mean something (praise >= 3, complaints <= 3).
            min_rating=min_r if min_r is not None and 3 <= min_r <= 5 else None,
            max_rating=max_r if max_r is not None and 1 <= max_r <= 3 else None,
            review_class_from_sql=bool(d.get("review_class_from_sql")) and needs_sql,
        )

    def _check(self, plan: Plan, linked_classes: list[str]) -> Plan:
        """Keep only filter values that exist; fill the class from the question."""
        # Value linking covers every category; only classes with reviews matter here
        # (a question about "Women's" products links the class 'womens').
        linked_classes = [c for c in linked_classes if c in self.classes]
        if plan.tpcds_class not in self.classes:
            plan.tpcds_class = None
        if plan.tpcds_category not in self.categories:
            plan.tpcds_category = None
        if plan.tpcds_class is None and len(linked_classes) == 1:
            plan.tpcds_class = linked_classes[0]
        if plan.tpcds_class is not None:
            plan.tpcds_category = self.classes[plan.tpcds_class]
        if linked_classes:
            plan.review_class_from_sql = False  # the question names its class itself
        if plan.review_class_from_sql:
            plan.tpcds_class = None  # decided after the SQL runs
        return plan
