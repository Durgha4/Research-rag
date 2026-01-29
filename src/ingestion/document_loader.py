"""
Document loading module for research papers.
Handles PDF loading and initial text extraction.
"""
from typing import List, Dict, Any
from pathlib import Path
import hashlib
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
# The modern standard
from langchain_core.documents import Document

from src.config import settings


class ResearchPaperLoader:
    """Loads and processes research paper PDFs."""
    
    def __init__(self, use_unstructured: bool = False):
        """
        Initialize the document loader.
        
        Args:
            use_unstructured: If True, uses UnstructuredPDFLoader for better layout detection.
        """
        self.use_unstructured = use_unstructured
    
    def load_pdf(self, pdf_path: str) -> tuple[List[Document], str]:
        """
        Load a PDF file and extract text.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (documents, paper_id)
        """
        pdf_path_obj = Path(pdf_path)
        
        if not pdf_path_obj.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        # Generate unique paper ID
        paper_id = self._generate_paper_id(pdf_path)
        
        # Load documents
        if self.use_unstructured:
            loader = UnstructuredPDFLoader(
                pdf_path,
                mode="elements",
                strategy="hi_res"
            )
        else:
            loader = PyPDFLoader(pdf_path)
        
        documents = loader.load()
        
        # Add metadata
        for doc in documents:
            doc.metadata.update({
                "paper_id": paper_id,
                "source_file": pdf_path_obj.name,
                "total_pages": len(documents)
            })
        
        print(f"✓ Loaded {len(documents)} pages from {pdf_path_obj.name}")
        print(f"✓ Paper ID: {paper_id}")
        
        return documents, paper_id
    
    def _generate_paper_id(self, pdf_path: str) -> str:
        """Generate a unique ID for the paper based on file path."""
        hash_obj = hashlib.md5(pdf_path.encode())
        return f"paper_{hash_obj.hexdigest()[:12]}"
    
    def merge_pages(self, documents: List[Document]) -> Document:
        """
        Merge all pages into a single document for better section detection.
        
        Args:
            documents: List of page documents
            
        Returns:
            Single merged document
        """
        full_text = "\n\n".join([doc.page_content for doc in documents])
        
        merged_doc = Document(
            page_content=full_text,
            metadata={
                **documents[0].metadata,
                "page_range": f"1-{len(documents)}"
            }
        )
        
        return merged_doc


def ingest_research_paper(pdf_path: str, use_unstructured: bool = False) -> str:
    """
    High-level function to ingest a research paper.
    
    Args:
        pdf_path: Path to the PDF file
        use_unstructured: Whether to use UnstructuredPDFLoader
        
    Returns:
        paper_id for the ingested paper
    """
    from src.ingestion.section_detector import SectionDetector
    from src.ingestion.section_chunker import SectionAwareChunker
    from src.ingestion.embedding_store import EmbeddingStore
    
    print(f"\n{'='*60}")
    print(f"INGESTING RESEARCH PAPER: {Path(pdf_path).name}")
    print(f"{'='*60}\n")
    
    # Step 1: Load document
    print("Step 1: Loading PDF...")
    loader = ResearchPaperLoader(use_unstructured=use_unstructured)
    documents, paper_id = loader.load_pdf(pdf_path)
    merged_doc = loader.merge_pages(documents)
    
    # Step 2: Detect sections
    print("\nStep 2: Detecting sections...")
    detector = SectionDetector()
    sections = detector.detect_sections(merged_doc)
    
    # Step 3: Create section-aware chunks
    print("\nStep 3: Creating section-aware chunks...")
    chunker = SectionAwareChunker()
    chunks = chunker.chunk_sections(sections, paper_id)
    
    # Step 4: Verify chunks
    print("\nStep 4: Verifying chunk-section assignments...")
    verified_chunks = chunker.verify_chunks(chunks)
    
    # Step 5: Generate embeddings and store
    print("\nStep 5: Generating embeddings and storing...")
    store = EmbeddingStore()
    store.add_chunks(verified_chunks, paper_id)
    
    print(f"\n{'='*60}")
    print(f"✓ INGESTION COMPLETE!")
    print(f"✓ Paper ID: {paper_id}")
    print(f"✓ Total chunks: {len(verified_chunks)}")
    print(f"{'='*60}\n")
    
    return paper_id
