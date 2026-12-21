"""Retrieval tests.

The first group runs the real Qdrant collection layout, indexing code and all
three search modes in embedded mode, with a tiny deterministic stand-in for the
embedding models, so it needs no model download and runs in CI. The last test
uses the real index and is skipped unless it has been built.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from analyst.config import settings
from analyst.retrieval import index as index_mod
from analyst.retrieval.embed import Sparse
from analyst.retrieval.search import Filters, ReviewSearch
from analyst.retrieval.store import COLLECTION, create_collection, get_client

DIM = 64


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _bucket(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest()[:8], 16)


class StubEmbedder:
    """Hashed bag-of-words: similar wording gives similar vectors. Deterministic."""

    model_name = "stub"
    device = "cpu"
    dim = DIM

    def dense_passages(self, texts: list[str], batch_size: int = 0) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in _tokens(t):
                out[i, _bucket(tok) % DIM] += 1.0
            out[i] /= max(np.linalg.norm(out[i]), 1e-9)
        return out

    def dense_query(self, text: str) -> np.ndarray:
        return self.dense_passages([text])[0]

    def sparse_passages(self, texts: list[str], batch_size: int = 0) -> list[Sparse]:
        return [self.sparse_query(t) for t in texts]

    def sparse_query(self, text: str) -> Sparse:
        counts = Counter(_bucket(tok) % 100_000 for tok in _tokens(text))
        idx = sorted(counts)
        return Sparse(idx, [float(counts[i]) for i in idx])


def _row(review_id: str, text: str, tpcds_class: str | None, rating: float) -> dict:
    return {
        "review_id": review_id,
        "source_category": "Electronics",
        "tpcds_category": "Electronics",
        "tpcds_class": tpcds_class,
        "parent_asin": "B" + review_id,
        "product_title": "Product " + review_id,
        "rating": rating,
        "review_ts": datetime(2022, 5, 1, tzinfo=UTC),
        "helpful_vote": 0,
        "verified_purchase": True,
        "title": "",
        "text": text,
    }


ROWS = [
    _row("R1", "battery drains fast and the headphones die in an hour", "audio", 1.0),
    _row("R2", "great sound and the battery lasts all day", "audio", 5.0),
    _row("R3", "the camera lens fogged up and photos are blurry", "cameras", 2.0),
    _row("R4", "television remote stopped working after a week", "televisions", 1.0),
]


@pytest.fixture
def search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReviewSearch:
    monkeypatch.setattr(settings, "qdrant_path", str(tmp_path / "qdrant"))
    client = get_client()
    create_collection(client, DIM)
    stub = StubEmbedder()
    index_mod.build(client, stub, ROWS, batch=2)  # type: ignore[arg-type]
    s = ReviewSearch(client=client, embedder=stub)  # type: ignore[arg-type]
    yield s
    s.close()


def test_point_id_is_stable_per_review() -> None:
    assert index_mod.point_id("ELEC-abc") == index_mod.point_id("ELEC-abc")
    assert index_mod.point_id("ELEC-abc") != index_mod.point_id("ELEC-abd")


def test_passage_text_prefixes_title_when_present() -> None:
    assert index_mod.passage_text("Great", "works") == "Great\nworks"
    assert index_mod.passage_text("", "works") == "works"
    assert index_mod.passage_text(None, "works") == "works"


def test_payload_keeps_citation_fields() -> None:
    p = index_mod.to_payload(ROWS[0])
    assert p["review_id"] == "R1" and p["text"] == ROWS[0]["text"]
    assert p["review_ts"].startswith("2022-05-01")


def test_upsert_is_idempotent(search: ReviewSearch) -> None:
    index_mod.build(search.client, search.embedder, ROWS, batch=4)  # reindex same rows
    assert search.client.count(COLLECTION, exact=True).count == len(ROWS)


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_each_mode_ranks_the_matching_review_first(search: ReviewSearch, mode: str) -> None:
    hits = search.search("battery drains fast", k=2, mode=mode)  # type: ignore[arg-type]
    assert hits[0].review_id == "R1"
    assert hits[0].payload["product_title"] == "Product R1"


def test_filters_restrict_class_and_rating(search: ReviewSearch) -> None:
    hits = search.search("battery", k=10, filters=Filters(tpcds_class="audio", max_rating=2))
    assert [h.review_id for h in hits] == ["R1"]


def test_empty_filters_mean_no_filter() -> None:
    assert Filters().to_qdrant() is None


@pytest.mark.requires_data
def test_real_index_finds_relevant_reviews() -> None:
    client = get_client()
    try:
        if not client.collection_exists(COLLECTION):
            pytest.skip("review index not built; run python -m analyst.retrieval.index")
        s = ReviewSearch(client=client)
        hits = s.search("headphones battery dies quickly", k=10)
        assert len(hits) == 10
        assert len({h.review_id for h in hits}) == 10
        text = " ".join(h.payload["text"].lower() for h in hits)
        assert "battery" in text or "charge" in text
    finally:
        client.close()
