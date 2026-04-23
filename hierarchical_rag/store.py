"""Storage primitives used by the hierarchical retriever.

Two independent stores on purpose:

* `FaissVectorStore` holds embeddings for the *child* chunks only. It returns
  ids + similarity scores for a query vector.
* `InMemoryDocStore` is a plain id -> Chunk map. Both parents and children
  live here so the retriever can fetch the full text of a child's parent.

Keeping them separate mirrors how production RAG stacks are built: a vector
DB (Pinecone/Weaviate/Chroma/FAISS) for ANN search, and a document store
(Postgres/Redis/S3) for full-text lookup.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "faiss is required. Install with `pip install faiss-cpu`."
    ) from e

from .chunker import Chunk


class InMemoryDocStore:
    """Trivial id -> Chunk store. Swap for Postgres/Redis in production."""

    def __init__(self) -> None:
        self._data: Dict[str, Chunk] = {}

    def add(self, chunks: Iterable[Chunk]) -> None:
        for c in chunks:
            self._data[c.id] = c

    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self._data.get(chunk_id)

    def get_many(self, ids: Iterable[str]) -> List[Chunk]:
        return [c for c in (self._data.get(i) for i in ids) if c is not None]

    def __len__(self) -> int:
        return len(self._data)


class FaissVectorStore:
    """Cosine-similarity FAISS store keyed by string ids.

    Uses `IndexFlatIP` on L2-normalized vectors, which is equivalent to cosine
    similarity. Flat is fine for demos; for millions of chunks switch to
    `IndexHNSWFlat` or `IndexIVFFlat` and train as appropriate.
    """

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        # FAISS stores dense integer ids; map them to our string chunk ids.
        self._int_to_id: List[str] = []
        self._id_to_int: Dict[str, int] = {}

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        if x.dtype != np.float32:
            x = x.astype(np.float32)
        faiss.normalize_L2(x)
        return x

    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids and vectors must have the same length")
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"vector dim {vectors.shape[1]} != index dim {self.dim}"
            )
        for i, cid in enumerate(ids):
            if cid in self._id_to_int:
                raise ValueError(f"id already in store: {cid}")
            self._id_to_int[cid] = len(self._int_to_id) + i
        self._int_to_id.extend(ids)
        self._index.add(self._normalize(vectors.copy()))

    def search(
        self, query: np.ndarray, k: int
    ) -> List[Tuple[str, float]]:
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.shape[1] != self.dim:
            raise ValueError(
                f"query dim {query.shape[1]} != index dim {self.dim}"
            )
        k = min(k, len(self._int_to_id))
        if k == 0:
            return []
        scores, idxs = self._index.search(self._normalize(query.copy()), k)
        out: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            out.append((self._int_to_id[idx], float(score)))
        return out

    def __len__(self) -> int:
        return len(self._int_to_id)
