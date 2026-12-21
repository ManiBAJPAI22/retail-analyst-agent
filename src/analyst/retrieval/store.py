"""Qdrant client factory and the review collection's layout."""

from __future__ import annotations

from qdrant_client import QdrantClient, models

from analyst.config import settings

COLLECTION = "reviews"
DENSE = "dense"
SPARSE = "bm25"
# Payload fields the researcher filters on; indexed on a Qdrant server.
KEYWORD_FIELDS = ("source_category", "tpcds_category", "tpcds_class", "parent_asin")


def get_client() -> QdrantClient:
    """Embedded (in-process, files on disk) if QDRANT_PATH is set, else the server."""
    path = settings.resolved_qdrant_path()
    if path is not None:
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path))
    return QdrantClient(url=settings.qdrant_url)


def is_embedded() -> bool:
    return settings.resolved_qdrant_path() is not None


def create_collection(client: QdrantClient, dim: int) -> None:
    client.create_collection(
        COLLECTION,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={
            # Qdrant computes IDF at query time from the collection's own statistics.
            SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    if is_embedded():
        return  # embedded mode scans payloads directly; it has no payload indexes
    for field in KEYWORD_FIELDS:
        client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, "rating", models.PayloadSchemaType.FLOAT)
    client.create_payload_index(COLLECTION, "review_ts", models.PayloadSchemaType.DATETIME)
