"""
Embedding generation and vector storage module using ChromaDB.
"""
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb
from chromadb.config import Settings as ChromaSettings
from src.config import settings


class EmbeddingStore:
    """Handles embedding generation and storage in ChromaDB."""
    
    def __init__(self):
        """Initialize embeddings and vector store."""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIRECTORY,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(
                name=settings.CHROMA_COLLECTION_NAME
            )
        except:
            self.collection = self.client.create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
        
        # Create LangChain wrapper
        self.vectorstore = Chroma(
            client=self.client,
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings
        )
    
    def add_chunks(self, chunks: List[Document], paper_id: str) -> None:
        """Add chunks to vector store with embeddings."""
        if not chunks:
            print("⚠ No chunks to add")
            return
        
        self._remove_paper(paper_id)
        
        batch_size = 100
        total_added = 0
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            try:
                self.vectorstore.add_documents(batch)
                total_added += len(batch)
                print(f"  ✓ Added batch {i//batch_size + 1}: {len(batch)} chunks")
            except Exception as e:
                print(f"  ✗ Error adding batch: {e}")
        
        print(f"✓ Total chunks stored: {total_added}")
    
    def _remove_paper(self, paper_id: str) -> None:
        """Remove all chunks for a specific paper."""
        try:
            results = self.collection.get(where={"paper_id": paper_id})
            if results and results['ids']:
                self.collection.delete(ids=results['ids'])
                print(f"✓ Removed {len(results['ids'])} existing chunks for paper {paper_id}")
        except Exception as e:
            print(f"⚠ Could not remove existing chunks: {e}")
    
    def get_retriever(
        self,
        paper_id: Optional[str] = None,
        sections: Optional[List[str]] = None,
        k: int = None
    ):
        """Get a retriever with optional filters."""
        k = k or settings.TOP_K_CHUNKS
        
        filters = {}
        if paper_id:
            filters["paper_id"] = paper_id
        if sections:
            filters["section"] = {"$in": sections}
        
        if filters:
            return self.vectorstore.as_retriever(
                search_kwargs={"k": k, "filter": filters}
            )
        
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
    
    def similarity_search(
        self,
        query: str,
        paper_id: Optional[str] = None,
        sections: Optional[List[str]] = None,
        k: int = None
    ) -> List[Document]:
        """Perform similarity search with optional filters."""
        k = k or settings.TOP_K_CHUNKS
        
        filters = {}
        if paper_id:
            filters["paper_id"] = paper_id
        if sections:
            filters["section"] = {"$in": sections}
        
        if filters:
            return self.vectorstore.similarity_search(
                query=query,
                k=k,
                filter=filters
            )
        
        return self.vectorstore.similarity_search(query=query, k=k)
    
    def get_stats(self, paper_id: Optional[str] = None) -> Dict[str, Any]:
        """Get statistics about stored documents."""
        try:
            if paper_id:
                results = self.collection.get(
                    where={"paper_id": paper_id},
                    include=["metadatas"]
                )
            else:
                results = self.collection.get(include=["metadatas"])
            
            total_chunks = len(results['ids']) if results['ids'] else 0
            
            section_counts = {}
            if results.get('metadatas'):
                for metadata in results['metadatas']:
                    section = metadata.get('section', 'Unknown')
                    section_counts[section] = section_counts.get(section, 0) + 1
            
            return {
                "total_chunks": total_chunks,
                "section_distribution": section_counts,
                "paper_id": paper_id
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {"error": str(e)}
