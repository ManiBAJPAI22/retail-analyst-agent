"""Dense and sparse (BM25) text embeddings for the review index.

Dense: a small sentence-transformers model (BAAI/bge-small-en-v1.5 by default),
run locally on a Mac GPU (Metal, MPS), CUDA or CPU, whichever is available. No API
cost. BGE models expect an instruction prefix on short search queries but not
on the passages being searched.

Sparse: BM25 term weights from fastembed. Qdrant applies the IDF part itself
(the collection's sparse vector uses the IDF modifier), so documents carry only
the term-frequency part and the index never needs global statistics at write time.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

from analyst.config import settings

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# About 1,000 characters. Covers ~97% of sampled reviews whole; the full text stays in
# the payload for quoting, only the embedding sees the truncated version.
MAX_SEQ_LENGTH = 256
SPARSE_MODEL = "Qdrant/bm25"


def best_device() -> str:
    if forced := os.environ.get("EMBED_DEVICE"):  # e.g. "cpu", to reproduce CI exactly
        return forced
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass(frozen=True)
class Sparse:
    indices: list[int]
    values: list[float]


class Embedder:
    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self.model_name = model_name or settings.embed_model
        self.device = device or best_device()

    @cached_property
    def _dense(self) -> SentenceTransformer:
        model = SentenceTransformer(self.model_name, device=self.device)
        model.max_seq_length = MAX_SEQ_LENGTH
        return model

    @cached_property
    def _sparse(self) -> SparseTextEmbedding:
        return SparseTextEmbedding(SPARSE_MODEL)

    @property
    def dim(self) -> int:
        # Renamed in sentence-transformers 6; keep the old name for earlier versions.
        get_dim = getattr(self._dense, "get_embedding_dimension", None) or (
            self._dense.get_sentence_embedding_dimension
        )
        dim = get_dim()
        assert dim is not None
        return int(dim)

    def _query_text(self, text: str) -> str:
        return BGE_QUERY_INSTRUCTION + text if "bge" in self.model_name.lower() else text

    def dense_passages(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        return self._dense.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def dense_query(self, text: str) -> np.ndarray:
        return self.dense_passages([self._query_text(text)])[0]

    def sparse_passages(self, texts: Iterable[str], batch_size: int = 256) -> list[Sparse]:
        return [
            Sparse(e.indices.tolist(), e.values.tolist())
            for e in self._sparse.embed(list(texts), batch_size=batch_size)
        ]

    def sparse_query(self, text: str) -> Sparse:
        e = next(iter(self._sparse.query_embed(text)))
        return Sparse(e.indices.tolist(), e.values.tolist())
