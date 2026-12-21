"""Review researcher: hybrid search over reviews with the plan's filters.

Filters are not relaxed when a search comes back empty: if no reviews exist for
the class asked about, the answer should say so rather than quote reviews of
other products (evaluation question C01 checks this).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from analyst.agents.planner import Plan
from analyst.retrieval.search import Filters, Hit, ReviewSearch
from analyst.tools.search import format_hits
from analyst.tracing import set_output, span


@dataclass
class Research:
    query: str
    filters: Filters | None  # None: the search was skipped (no class to search for)
    hits: list[Hit] = field(default_factory=list)
    seconds: float = 0.0

    def passages(self) -> str:
        return format_hits(self.hits)


class Researcher:
    def __init__(self, search: ReviewSearch | None = None, k: int = 10) -> None:
        self._search = search
        self.k = k

    @property
    def search(self) -> ReviewSearch:
        if self._search is None:
            self._search = ReviewSearch()
        return self._search

    def research(self, plan: Plan, tpcds_class: str | None = None,
                 tpcds_category: str | None = None) -> Research:
        filters = Filters(
            tpcds_category=tpcds_category or plan.tpcds_category,
            tpcds_class=tpcds_class or plan.tpcds_class,
            min_rating=plan.min_rating,
            max_rating=plan.max_rating,
        )
        query = plan.review_query or ""
        started = time.monotonic()
        with span("tool.search_reviews", "RETRIEVER",
                  input_value={"query": query, **filters.__dict__},
                  **{"tool.name": "search_reviews"}) as s:
            hits = self.search.search(query, k=self.k, filters=filters)
            set_output(s, [h.review_id for h in hits])
        return Research(query=query, filters=filters, hits=hits,
                        seconds=time.monotonic() - started)
