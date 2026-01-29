"""
Section-aware chunking module.
Creates chunks that respect section boundaries and verifies assignments.
"""
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from src.config import settings
from src.ingestion.section_detector import Section


class SectionAwareChunker:
    """Creates section-aware chunks with verification."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.llm = ChatGroq(
            model=settings.LLM_MODEL,
            temperature=0.0
        )
    
    def chunk_sections(self, sections: List[Section], paper_id: str) -> List[Document]:
        """Create chunks that stay within section boundaries."""
        all_chunks = []
        
        for section in sections:
            if len(section.content) < settings.MIN_CHUNK_SIZE:
                continue
            
            section_chunks = self.text_splitter.split_text(section.content)
            
            for i, chunk_text in enumerate(section_chunks):
                chunk_doc = Document(
                    page_content=chunk_text,
                    metadata={
                        "paper_id": paper_id,
                        "section": section.canonical_name,
                        "section_title": section.title,
                        "section_confidence": section.confidence,
                        "chunk_index": i,
                        "total_chunks_in_section": len(section_chunks),
                        "chunk_id": f"{paper_id}_{section.canonical_name}_{i}"
                    }
                )
                all_chunks.append(chunk_doc)
        
        print(f"✓ Created {len(all_chunks)} chunks across {len(sections)} sections")
        
        section_counts = {}
        for chunk in all_chunks:
            section_name = chunk.metadata["section"]
            section_counts[section_name] = section_counts.get(section_name, 0) + 1
        
        for section_name, count in sorted(section_counts.items()):
            print(f"  - {section_name}: {count} chunks")
        
        return all_chunks
    
    def verify_chunks(self, chunks: List[Document]) -> List[Document]:
        """Verify that each chunk belongs to its assigned section."""
        verified_chunks = []
        reassigned_count = 0
        
        for chunk in chunks:
            if chunk.metadata["section_confidence"] >= 0.9:
                verified_chunks.append(chunk)
                continue
            
            is_correct, confidence, suggested_section = self._verify_chunk_section(
                chunk.page_content,
                chunk.metadata["section"]
            )
            
            if is_correct:
                chunk.metadata["verification_confidence"] = confidence
                verified_chunks.append(chunk)
            else:
                print(f"  ⚠ Reassigning chunk from '{chunk.metadata['section']}' to '{suggested_section}'")
                chunk.metadata["section"] = suggested_section
                chunk.metadata["section_reassigned"] = True
                chunk.metadata["verification_confidence"] = confidence
                verified_chunks.append(chunk)
                reassigned_count += 1
        
        if reassigned_count > 0:
            print(f"✓ Verified chunks: {reassigned_count} reassigned")
        else:
            print(f"✓ All chunks verified successfully")
        
        return verified_chunks
    
    def _verify_chunk_section(
        self,
        chunk_text: str,
        assigned_section: str
    ) -> tuple[bool, float, str]:
        """Verify if chunk belongs to assigned section using LLM."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are verifying if a text chunk belongs to its assigned section in a research paper.
            
            Canonical sections: {canonical_sections}
            
            Analyze the chunk and respond ONLY in this format:
            CORRECT: YES/NO
            CONFIDENCE: <0.0-1.0>
            SUGGESTED_SECTION: <section_name>
            REASONING: <brief explanation>"""),
            ("user", """Assigned Section: {assigned_section}
            
            Chunk Text:
            {chunk_text}
            
            Does this chunk belong to the assigned section?""")
        ])
        
        chunk_preview = chunk_text[:800]
        
        try:
            response = self.llm.invoke(
                prompt.format_messages(
                    canonical_sections=", ".join(settings.CANONICAL_SECTIONS),
                    assigned_section=assigned_section,
                    chunk_text=chunk_preview
                )
            )
            
            import re
            text = response.content
            
            correct_match = re.search(r'CORRECT:\s*(YES|NO)', text, re.IGNORECASE)
            confidence_match = re.search(r'CONFIDENCE:\s*([\d.]+)', text)
            suggested_match = re.search(r'SUGGESTED_SECTION:\s*([^\n]+)', text)
            
            is_correct = correct_match.group(1).upper() == "YES" if correct_match else True
            confidence = float(confidence_match.group(1)) if confidence_match else 0.5
            suggested = suggested_match.group(1).strip() if suggested_match else assigned_section
            
            return is_correct, confidence, suggested
            
        except Exception as e:
            print(f"  ⚠ Verification error: {e}")
            return True, 0.5, assigned_section
