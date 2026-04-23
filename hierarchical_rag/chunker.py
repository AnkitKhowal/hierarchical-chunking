"""Hierarchical chunker: builds a parent-child tree of text chunks.

Strategy
--------
Level 0 : the whole document (root, not stored for retrieval).
Level 1 : "parent" chunks. Built by grouping paragraphs until a target size
          (in words) is reached. Structural boundaries (blank lines, Markdown
          headings) are preferred, so parents rarely cut mid-thought.
Level 2 : "child" chunks. Each parent is split into smaller, sentence-based
          windows with optional overlap. Children store `parent_id` so we can
          walk back up the tree at retrieval time ("small-to-big").

Only the child chunks get embedded. Parents are fetched by id from a doc store
and returned as context to the LLM.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import List, Optional


# Word-based approximation of tokens. Good enough for chunk-size control and
# keeps the library dependency-free (no tokenizer needed).
_WORD_RE = re.compile(r"\S+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in _PARAGRAPH_RE.split(text) if p.strip()]


def _split_sentences(text: str) -> List[str]:
    # Simple, regex-based sentence splitter. For production, swap in spaCy/NLTK.
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


@dataclass
class Chunk:
    """A node in the hierarchical chunk tree."""

    id: str
    text: str
    level: int  # 1 = parent, 2 = child
    parent_id: Optional[str] = None
    doc_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class HierarchicalChunker:
    """Splits a document into a two-level parent/child tree.

    Parameters
    ----------
    parent_size : target word count per parent chunk.
    child_size  : target word count per child chunk.
    child_overlap : number of words of overlap between adjacent children.
    """

    def __init__(
        self,
        parent_size: int = 400,
        child_size: int = 100,
        child_overlap: int = 20,
    ) -> None:
        if child_size <= 0 or parent_size <= 0:
            raise ValueError("parent_size and child_size must be positive")
        if child_overlap < 0 or child_overlap >= child_size:
            raise ValueError("child_overlap must be in [0, child_size)")
        if child_size > parent_size:
            raise ValueError("child_size must be <= parent_size")
        self.parent_size = parent_size
        self.child_size = child_size
        self.child_overlap = child_overlap

    def split(self, document: str, doc_id: Optional[str] = None) -> List[Chunk]:
        """Return a flat list containing both parent and child chunks."""
        if not document or not document.strip():
            return []
        doc_id = doc_id or str(uuid.uuid4())

        parents = self._build_parents(document, doc_id)
        chunks: List[Chunk] = list(parents)
        for parent in parents:
            chunks.extend(self._build_children(parent))
        return chunks

    # ------------------------------------------------------------------ parents

    def _build_parents(self, document: str, doc_id: str) -> List[Chunk]:
        """Group paragraphs into parent chunks near `parent_size` words.

        We never split a paragraph across two parents — keeping structural
        boundaries avoids parents that begin or end mid-thought.
        """
        paragraphs = _split_paragraphs(document)
        parents: List[Chunk] = []
        buf: List[str] = []
        buf_words = 0

        def flush() -> None:
            nonlocal buf, buf_words
            if not buf:
                return
            text = "\n\n".join(buf).strip()
            parents.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    text=text,
                    level=1,
                    doc_id=doc_id,
                    metadata={"word_count": _word_count(text)},
                )
            )
            buf, buf_words = [], 0

        for para in paragraphs:
            pw = _word_count(para)

            # A single paragraph larger than parent_size is kept as its own
            # parent rather than silently truncated. The child splitter will
            # still cut it into retrievable windows.
            if pw >= self.parent_size:
                flush()
                parents.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        text=para,
                        level=1,
                        doc_id=doc_id,
                        metadata={"word_count": pw, "oversized": True},
                    )
                )
                continue

            if buf_words + pw > self.parent_size and buf:
                flush()
            buf.append(para)
            buf_words += pw

        flush()
        return parents

    # ------------------------------------------------------------------ children

    def _build_children(self, parent: Chunk) -> List[Chunk]:
        """Sliding window of sentences until each child ~ child_size words."""
        sentences = _split_sentences(parent.text)
        if not sentences:
            return []

        children: List[Chunk] = []
        window: List[str] = []
        window_words = 0

        def emit(next_window: List[str]) -> None:
            text = " ".join(next_window).strip()
            if not text:
                return
            children.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    text=text,
                    level=2,
                    parent_id=parent.id,
                    doc_id=parent.doc_id,
                    metadata={
                        "word_count": _word_count(text),
                        "position": len(children),
                    },
                )
            )

        for sent in sentences:
            sw = _word_count(sent)
            # Oversized sentence: force-split by words to respect child_size.
            if sw > self.child_size:
                if window:
                    emit(window)
                    window, window_words = [], 0
                words = _WORD_RE.findall(sent)
                step = self.child_size - self.child_overlap
                for i in range(0, len(words), step):
                    piece = " ".join(words[i : i + self.child_size])
                    emit([piece])
                continue

            if window_words + sw > self.child_size and window:
                emit(window)
                # Keep the tail of the previous window as overlap.
                tail: List[str] = []
                tail_words = 0
                for s in reversed(window):
                    s_words = _word_count(s)
                    if tail_words + s_words > self.child_overlap:
                        break
                    tail.insert(0, s)
                    tail_words += s_words
                window = tail
                window_words = tail_words

            window.append(sent)
            window_words += sw

        if window:
            emit(window)
        return children
