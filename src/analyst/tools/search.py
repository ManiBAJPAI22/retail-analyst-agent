"""Review search as an agent tool: arguments in, compact citable text out."""

from __future__ import annotations

from typing import Any

from analyst.retrieval.search import Filters, Hit, ReviewSearch

MAX_K = 20
SNIPPET_CHARS = 400


def format_hits(hits: list[Hit]) -> str:
    if not hits:
        return "No matching reviews."
    lines = []
    for h in hits:
        p = h.payload
        cls = f"{p.get('tpcds_category')}/{p.get('tpcds_class') or '-'}"
        text = " ".join(str(p.get("text", "")).split())
        if len(text) > SNIPPET_CHARS:
            text = text[:SNIPPET_CHARS] + "..."
        date = str(p.get("review_ts", ""))[:10]
        lines.append(
            f"[{h.review_id}] rating {p.get('rating'):.0f}/5, {date}, {cls}, "
            f"product: {p.get('product_title') or 'unknown'}\n  {text}"
        )
    return "\n".join(lines)


class ReviewSearchTool:
    def __init__(self, search: ReviewSearch | None = None) -> None:
        self._search = search

    @property
    def search(self) -> ReviewSearch:
        if self._search is None:
            self._search = ReviewSearch()
        return self._search

    def run(self, args: dict[str, Any]) -> tuple[str, list[Hit]]:
        query = str(args.get("query") or "").strip()
        if not query:
            return "ERROR: 'query' is required", []
        k = max(1, min(int(args.get("k") or 10), MAX_K))
        filters = Filters(
            tpcds_category=args.get("tpcds_category") or None,
            tpcds_class=args.get("tpcds_class") or None,
            min_rating=_num(args.get("min_rating")),
            max_rating=_num(args.get("max_rating")),
        )
        hits = self.search.search(query, k=k, filters=filters)
        return format_hits(hits), hits


def _num(v: Any) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None
