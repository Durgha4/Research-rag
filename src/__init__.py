"""Research Paper Section-Aware RAG System."""
__version__ = "1.0.0"

from src.config import settings
from src.ingestion import ingest_research_paper
from src.orchestration import query_paper, create_rag_graph

__all__ = [
    "settings",
    "ingest_research_paper",
    "query_paper",
    "create_rag_graph"
]
