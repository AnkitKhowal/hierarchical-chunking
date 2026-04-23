"""Hierarchical chunking RAG: small-to-big retrieval over a parent-child tree."""

from . import _bootstrap  # noqa: F401  side-effect only; must be first

from .chunker import Chunk, HierarchicalChunker
from .ocr import OcrResult, SpellCorrector, clean_ocr_text, ocr_image, ocr_images
from .retriever import HierarchicalRetriever, RetrievedContext
from .store import FaissVectorStore, InMemoryDocStore

__all__ = [
    "Chunk",
    "HierarchicalChunker",
    "FaissVectorStore",
    "InMemoryDocStore",
    "HierarchicalRetriever",
    "RetrievedContext",
    "OcrResult",
    "SpellCorrector",
    "clean_ocr_text",
    "ocr_image",
    "ocr_images",
]
