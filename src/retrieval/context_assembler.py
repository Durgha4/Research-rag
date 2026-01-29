"""
Context assembly module.
Handles deduplication, ordering, and token budget management for retrieved chunks.
"""
from typing import List, Dict
from langchain_core.documents import Document
import tiktoken
from src.config import settings


class ContextAssembler:
    """Assembles retrieved chunks into coherent context."""
    
    def __init__(self):
        self.encoding = tiktoken.encoding_for_model("gpt-4")
        self.max_tokens = settings.MAX_CONTEXT_TOKENS
    
    def assemble_context(
        self,
        chunks: List[Document],
        query: str
    ) -> Dict:
        """
        Assemble chunks into context with token management.
        
        Args:
            chunks: Retrieved document chunks
            query: Original query for relevance ordering
            
        Returns:
            Dictionary with assembled context and metadata
        """
        if not chunks:
            return {
                "context": "",
                "chunks_used": 0,
                "total_tokens": 0,
                "sections_covered": []
            }
        
        # Step 1: Deduplicate chunks
        deduplicated = self._deduplicate_chunks(chunks)
        
        # Step 2: Order chunks by section and position
        ordered = self._order_chunks(deduplicated)
        
        # Step 3: Apply token budget
        final_chunks = self._apply_token_budget(ordered)
        
        # Step 4: Format context
        context = self._format_context(final_chunks)
        
        # Gather metadata
        sections_covered = list(set(
            chunk.metadata.get('section', 'Unknown')
            for chunk in final_chunks
        ))
        
        total_tokens = self._count_tokens(context)
        
        return {
            "context": context,
            "chunks_used": len(final_chunks),
            "total_tokens": total_tokens,
            "sections_covered": sections_covered,
            "chunks": final_chunks
        }
    
    def _deduplicate_chunks(self, chunks: List[Document]) -> List[Document]:
        """Remove duplicate or highly overlapping chunks."""
        if not chunks:
            return []
        
        unique_chunks = []
        seen_content = set()
        
        for chunk in chunks:
            # Use first 200 chars as fingerprint
            fingerprint = chunk.page_content[:200].strip()
            
            if fingerprint not in seen_content:
                unique_chunks.append(chunk)
                seen_content.add(fingerprint)
        
        if len(unique_chunks) < len(chunks):
            print(f"  ℹ Removed {len(chunks) - len(unique_chunks)} duplicate chunks")
        
        return unique_chunks
    
    def _order_chunks(self, chunks: List[Document]) -> List[Document]:
        """Order chunks by section hierarchy and chunk index."""
        # Define section priority
        section_priority = {
            "Abstract": 0,
            "Introduction": 1,
            "Related Work": 2,
            "Literature Review": 2,
            "Methodology": 3,
            "Methods": 3,
            "Experimental Setup": 4,
            "Results": 5,
            "Discussion": 6,
            "Conclusion": 7,
            "Future Work": 8,
            "References": 9,
            "Acknowledgments": 10,
            "Other": 99
        }
        
        # Sort by section priority, then by chunk index
        sorted_chunks = sorted(
            chunks,
            key=lambda x: (
                section_priority.get(x.metadata.get('section', 'Other'), 99),
                x.metadata.get('chunk_index', 0)
            )
        )
        
        return sorted_chunks
    
    def _apply_token_budget(self, chunks: List[Document]) -> List[Document]:
        """
        Select chunks that fit within token budget.
        
        Args:
            chunks: Ordered chunks
            
        Returns:
            Chunks that fit within budget
        """
        selected_chunks = []
        total_tokens = 0
        
        for chunk in chunks:
            chunk_tokens = self._count_tokens(chunk.page_content)
            
            if total_tokens + chunk_tokens <= self.max_tokens:
                selected_chunks.append(chunk)
                total_tokens += chunk_tokens
            else:
                # Token budget exceeded
                break
        
        if len(selected_chunks) < len(chunks):
            print(f"  ℹ Token budget: using {len(selected_chunks)}/{len(chunks)} chunks ({total_tokens} tokens)")
        
        return selected_chunks
    
    def _format_context(self, chunks: List[Document]) -> str:
        """
        Format chunks into a coherent context string.
        
        Args:
            chunks: Final selected chunks
            
        Returns:
            Formatted context string
        """
        if not chunks:
            return ""
        
        context_parts = []
        current_section = None
        
        for chunk in chunks:
            section = chunk.metadata.get('section', 'Unknown')
            
            # Add section header if section changes
            if section != current_section:
                context_parts.append(f"\n## {section}\n")
                current_section = section
            
            # Add chunk content
            context_parts.append(chunk.page_content)
            context_parts.append("\n")
        
        return "\n".join(context_parts).strip()
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        try:
            return len(self.encoding.encode(text))
        except:
            # Fallback: approximate
            return len(text) // 4
