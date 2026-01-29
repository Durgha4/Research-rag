"""
Test module for Research Paper RAG system.
"""
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from src.config import settings
from src.orchestration.state import create_initial_state


class TestConfiguration(unittest.TestCase):
    """Test configuration settings."""
    
    def test_settings_loaded(self):
        """Test that settings are properly loaded."""
        self.assertIsNotNone(settings.LLM_MODEL)
        self.assertIsNotNone(settings.CANONICAL_SECTIONS)
        self.assertGreater(len(settings.CANONICAL_SECTIONS), 0)
    
    def test_canonical_sections(self):
        """Test canonical sections list."""
        expected_sections = [
            "Abstract", "Introduction", "Methodology", 
            "Results", "Conclusion"
        ]
        for section in expected_sections:
            self.assertIn(section, settings.CANONICAL_SECTIONS)


class TestState(unittest.TestCase):
    """Test state management."""
    
    def test_create_initial_state(self):
        """Test initial state creation."""
        state = create_initial_state("test query", "paper_123")
        
        self.assertEqual(state["query"], "test query")
        self.assertEqual(state["paper_id"], "paper_123")
        self.assertEqual(state["refinement_iteration"], 0)
        self.assertFalse(state["needs_retrieval"])
        self.assertEqual(len(state["iteration_history"]), 0)


class TestQueryAnalyzer(unittest.TestCase):
    """Test query analysis."""
    
    @patch('src.retrieval.query_analyzer.ChatOpenAI')
    def test_needs_retrieval_detection(self, mock_llm):
        """Test retrieval need detection."""
        from src.retrieval.query_analyzer import QueryAnalyzer
        
        analyzer = QueryAnalyzer()
        
        # Test document-specific query
        result = analyzer._needs_retrieval("What methodology was used in the paper?")
        self.assertTrue(result)
        
        # Test general query
        result = analyzer._needs_retrieval("What is machine learning?")
        # May vary based on implementation


class TestContextAssembler(unittest.TestCase):
    """Test context assembly."""
    
    def test_token_counting(self):
        """Test token counting."""
        from src.retrieval.context_assembler import ContextAssembler
        
        assembler = ContextAssembler()
        text = "This is a test sentence."
        tokens = assembler._count_tokens(text)
        
        self.assertGreater(tokens, 0)
        self.assertLess(tokens, 20)
    
    def test_chunk_deduplication(self):
        """Test chunk deduplication."""
        from src.retrieval.context_assembler import ContextAssembler
        from langchain.schema import Document
        
        assembler = ContextAssembler()
        
        # Create duplicate chunks
        chunks = [
            Document(page_content="This is duplicate content", metadata={}),
            Document(page_content="This is duplicate content", metadata={}),
            Document(page_content="This is unique content", metadata={})
        ]
        
        deduplicated = assembler._deduplicate_chunks(chunks)
        
        self.assertEqual(len(deduplicated), 2)


class TestIntegration(unittest.TestCase):
    """Integration tests."""
    
    @unittest.skip("Requires actual PDF and API key")
    def test_full_ingestion_pipeline(self):
        """Test full ingestion pipeline."""
        from src.ingestion import ingest_research_paper
        
        # This would require an actual PDF file
        pdf_path = "test_paper.pdf"
        if Path(pdf_path).exists():
            paper_id = ingest_research_paper(pdf_path)
            self.assertIsNotNone(paper_id)
            self.assertTrue(paper_id.startswith("paper_"))
    
    @unittest.skip("Requires ingested paper and API key")
    def test_full_query_pipeline(self):
        """Test full query pipeline."""
        from src.orchestration import query_paper
        
        paper_id = "paper_test123"
        query = "What is the main contribution?"
        
        result = query_paper(query, paper_id, verbose=False)
        
        self.assertIn("answer", result)
        self.assertIn("confidence", result)


def run_tests():
    """Run all tests."""
    unittest.main(argv=[''], verbosity=2, exit=False)


if __name__ == "__main__":
    run_tests()
