"""Small-to-big retriever.

Pipeline
--------
1. Chunk documents hierarchically (parents + children).
2. Embed only the *children* and put them in FAISS.
3. Keep both parents and children in the doc store.
4. At query time:
     a. Search FAISS with the query embedding -> top-k child ids.
     b. Resolve each child's `parent_id` and fetch the parent.
     c. De-duplicate parents (several children often share one parent).
     d. Return parents as context, preserving the best child score per parent.

This gives precise retrieval (small chunks embed well) with rich context
(parents carry the surrounding paragraph/section).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from .chunker import Chunk, HierarchicalChunker
from .store import FaissVectorStore, InMemoryDocStore


# Embedder is any callable: list[str] -> np.ndarray of shape (n, dim).
Embedder = Callable[[Sequence[str]], np.ndarray]


@dataclass
class RetrievedContext:
    """A parent chunk returned to the caller, with provenance.

    Attributes
    ----------
    parent : the parent chunk whose text should be fed to the LLM.
    score  : similarity score of the *best-matching child* under this parent.
    matched_children : the child chunks that actually fired, most relevant
                       first. Useful for citation / highlighting.
    """

    parent: Chunk
    score: float
    matched_children: List[Chunk]


class HierarchicalRetriever:
    def __init__(
        self,
        embedder: Embedder,
        chunker: Optional[HierarchicalChunker] = None,
        vector_store: Optional[FaissVectorStore] = None,
        doc_store: Optional[InMemoryDocStore] = None,
    ) -> None:
        self.embedder = embedder
        self.chunker = chunker or HierarchicalChunker()
        self.doc_store = doc_store or InMemoryDocStore()
        self._vector_store = vector_store  # created lazily once we know dim

    # ----------------------------------------------------------------- ingest

    def add_document(self, text: str, doc_id: Optional[str] = None) -> int:
        """Chunk, embed, and index a document. Returns number of children added."""
        chunks = self.chunker.split(text, doc_id=doc_id)
        if not chunks:
            return 0
        self.doc_store.add(chunks)

        children = [c for c in chunks if c.level == 2]
        if not children:
            return 0

        vectors = self._embed([c.text for c in children])
        if self._vector_store is None:
            self._vector_store = FaissVectorStore(dim=vectors.shape[1])
        self._vector_store.add([c.id for c in children], vectors)
        return len(children)

    # ---------------------------------------------------------------- retrieve

    def retrieve(
        self,
        query: str,
        k: int = 4,
        child_candidates: Optional[int] = None,
    ) -> List[RetrievedContext]:
        """Return up to `k` unique parents, ranked by best child score.

        Parameters
        ----------
        k : max number of parent contexts to return.
        child_candidates : how many children to pull from FAISS before
                           collapsing to parents. Defaults to ``4 * k`` so
                           we have enough diversity to find k distinct parents.
        """
        if self._vector_store is None or len(self._vector_store) == 0:
            return []
        if not query or not query.strip():
            return []

        child_candidates = child_candidates or max(k * 4, k)
        q_vec = self._embed([query])
        hits = self._vector_store.search(q_vec, k=child_candidates)

        # Collapse children -> parents, keeping the best child score per parent
        # and recording which children contributed.
        best_score: dict = {}
        parent_order: List[str] = []
        parent_children: dict = {}

        for child_id, score in hits:
            child = self.doc_store.get(child_id)
            if child is None or child.parent_id is None:
                continue
            pid = child.parent_id
            if pid not in best_score:
                best_score[pid] = score
                parent_order.append(pid)
                parent_children[pid] = [child]
            else:
                parent_children[pid].append(child)
                # Children are already in descending score order from FAISS,
                # so the first occurrence is automatically the best.

        results: List[RetrievedContext] = []
        for pid in parent_order[:k]:
            parent = self.doc_store.get(pid)
            if parent is None:
                continue
            results.append(
                RetrievedContext(
                    parent=parent,
                    score=best_score[pid],
                    matched_children=parent_children[pid],
                )
            )
        return results

    # ---------------------------------------------------------------- helpers

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.embedder(texts)
        if not isinstance(vecs, np.ndarray):
            vecs = np.asarray(vecs)
        if vecs.ndim != 2:
            raise ValueError("embedder must return a 2-D array")
        if vecs.dtype != np.float32:
            vecs = vecs.astype(np.float32)
        return vecs
