"""Search the review index: dense, sparse (BM25) or hybrid.

Hybrid search takes the top candidates from each of the dense and BM25 searches
and merges them with reciprocal rank fusion (RRF), which needs no score
calibration between the two. All three modes are kept so the evaluation can
measure what each one adds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from qdrant_client import QdrantClient, models

from analyst.retrieval.embed import Embedder
from analyst.retrieval.store import COLLECTION, DENSE, SPARSE, get_client

Mode = Literal["dense", "sparse", "hybrid"]


@dataclass(frozen=True)
class Hit:
    review_id: str
    score: float
    payload: dict[str, Any]


@dataclass(frozen=True)
class Filters:
    source_category: str | None = None
    tpcds_category: str | None = None
    tpcds_class: str | None = None
    min_rating: float | None = None
    max_rating: float | None = None

    def to_qdrant(self) -> models.Filter | None:
        must: list[models.Condition] = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in (
                ("source_category", self.source_category),
                ("tpcds_category", self.tpcds_category),
                ("tpcds_class", self.tpcds_class),
            )
            if value is not None
        ]
        if self.min_rating is not None or self.max_rating is not None:
            must.append(
                models.FieldCondition(
                    key="rating", range=models.Range(gte=self.min_rating, lte=self.max_rating)
                )
            )
        return models.Filter(must=must) if must else None


class ReviewSearch:
    def __init__(self, client: QdrantClient | None = None, embedder: Embedder | None = None):
        self.client = client or get_client()
        self.embedder = embedder or Embedder()

    def search(
        self,
        query: str,
        k: int = 10,
        mode: Mode = "hybrid",
        filters: Filters | None = None,
        candidates: int = 50,
    ) -> list[Hit]:
        qfilter = (filters or Filters()).to_qdrant()
        if mode == "dense":
            result = self.client.query_points(
                COLLECTION,
                query=self.embedder.dense_query(query).tolist(),
                using=DENSE,
                query_filter=qfilter,
                limit=k,
                with_payload=True,
            )
        elif mode == "sparse":
            result = self.client.query_points(
                COLLECTION,
                query=self._sparse(query),
                using=SPARSE,
                query_filter=qfilter,
                limit=k,
                with_payload=True,
            )
        else:
            result = self.client.query_points(
                COLLECTION,
                prefetch=[
                    models.Prefetch(
                        query=self.embedder.dense_query(query).tolist(),
                        using=DENSE,
                        filter=qfilter,
                        limit=candidates,
                    ),
                    models.Prefetch(
                        query=self._sparse(query), using=SPARSE, filter=qfilter, limit=candidates
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k,
                with_payload=True,
            )
        return [
            Hit(review_id=str(p.payload["review_id"]), score=p.score, payload=dict(p.payload))
            for p in result.points
            if p.payload is not None
        ]

    def _sparse(self, query: str) -> models.SparseVector:
        s = self.embedder.sparse_query(query)
        return models.SparseVector(indices=s.indices, values=s.values)

    def close(self) -> None:
        self.client.close()
