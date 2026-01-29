"""
Section-aware retrieval module.
Retrieves relevant chunks filtered by sections.
"""
from typing import List, Dict, Optional
from langchain_core.documents import Document
from src.config import settings
from src.ingestion.embedding_store import EmbeddingStore


class SectionAwareRetriever:
    """Retrieves chunks with section-awareness."""
    
    def __init__(self):
        self.store = EmbeddingStore()
    
    def retrieve(
        self,
        query: str,
        paper_id: str,
        sections: Optional[List[str]] = None,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve relevant chunks filtered by sections.
        
        Args:
            query: Search query
            paper_id: Target paper ID
            sections: List of sections to search in (None = all sections)
            k: Number of chunks to retrieve
            
        Returns:
            List of relevant documents
        """
        k = k or settings.TOP_K_CHUNKS
        
        print(f"\n{'='*60}")
        print(f"RETRIEVING CHUNKS")
        print(f"{'='*60}")
        print(f"Query: {query}")
        print(f"Paper ID: {paper_id}")
        print(f"Sections: {sections if sections else 'All'}")
        print(f"Top-K: {k}")
        
        # Retrieve with section filter
        if sections:
            results = self.store.similarity_search(
                query=query,
                paper_id=paper_id,
                sections=sections,
                k=k
            )
        else:
            results = self.store.similarity_search(
                query=query,
                paper_id=paper_id,
                k=k
            )
        
        print(f"\n✓ Retrieved {len(results)} chunks")
        
        # Display retrieved chunks
        for i, doc in enumerate(results, 1):
            section = doc.metadata.get('section', 'Unknown')
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"  {i}. [{section}] {preview}...")
        
        print(f"{'='*60}\n")
        
        return results
    
    def retrieve_with_scores(
        self,
        query: str,
        paper_id: str,
        sections: Optional[List[str]] = None,
        k: Optional[int] = None
    ) -> List[tuple[Document, float]]:
        """
        Retrieve chunks with relevance scores.
        
        Args:
            query: Search query
            paper_id: Target paper ID
            sections: List of sections to search in
            k: Number of chunks to retrieve
            
        Returns:
            List of (document, score) tuples
        """
        k = k or settings.TOP_K_CHUNKS
        
        # Build filter
        filters = {"paper_id": paper_id}
        if sections:
            filters["section"] = {"$in": sections}
        
        # Retrieve with scores
        results = self.store.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filters
        )
        
        # Filter by relevance threshold
        filtered_results = [
            (doc, score) for doc, score in results
            if score >= settings.RELEVANCE_THRESHOLD
        ]
        
        return filtered_results
    
    def expand_retrieval(
        self,
        query: str,
        paper_id: str,
        current_sections: List[str],
        expansion_strategy: str = "adjacent"
    ) -> List[Document]:
        """
        Expand retrieval to adjacent or related sections.
        
        Args:
            query: Search query
            paper_id: Target paper ID
            current_sections: Currently searched sections
            expansion_strategy: "adjacent" or "all"
            
        Returns:
            Additional retrieved documents
        """
        if expansion_strategy == "adjacent":
            section_order = [
                "Abstract", "Introduction", "Related Work", "Literature Review",
                "Methodology", "Methods", "Experimental Setup",
                "Results", "Discussion", "Conclusion", "Future Work"
            ]
            
            expanded_sections = set(current_sections)
            for section in current_sections:
                try:
                    idx = section_order.index(section)
                    if idx > 0:
                        expanded_sections.add(section_order[idx - 1])
                    if idx < len(section_order) - 1:
                        expanded_sections.add(section_order[idx + 1])
                except ValueError:
                    pass
            
            new_sections = list(expanded_sections - set(current_sections))
        else:
            new_sections = None
        
        print(f"🔄 Expanding retrieval to sections: {new_sections if new_sections else 'All'}")
        
        return self.retrieve(
            query=query,
            paper_id=paper_id,
            sections=new_sections,
            k=settings.TOP_K_CHUNKS
        )
