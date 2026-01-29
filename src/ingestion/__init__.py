"""Ingestion module for document loading and processing."""
from .document_loader import ResearchPaperLoader, ingest_research_paper
from .section_detector import SectionDetector, Section
from .section_chunker import SectionAwareChunker
from .embedding_store import EmbeddingStore

__all__ = [
    "ResearchPaperLoader",
    "ingest_research_paper",
    "SectionDetector",
    "Section",
    "SectionAwareChunker",
    "EmbeddingStore"
]
