"""
State definition for LangGraph workflow.
Defines the state structure for the RAG pipeline.
"""
from typing import TypedDict, List, Dict, Optional, Annotated
import operator


class AgentState(TypedDict):
    """State for the RAG agent workflow."""
    
    # Input
    query: str
    paper_id: str
    
    # Query Analysis
    needs_retrieval: bool
    query_type: str
    relevant_sections: List[str]
    section_confidence: float
    
    # Retrieval
    retrieved_chunks: List[Dict]
    chunks_used: int
    
    # Context
    context: str
    total_tokens: int
    sections_covered: List[str]
    
    # Answer Generation
    answer: str
    sources: List[str]
    
    # Evaluation
    confidence: float
    evaluation_reasoning: str
    issues: List[str]
    needs_refinement: bool
    
    # Refinement
    refinement_iteration: int
    refinement_strategy: str
    max_iterations_reached: bool
    
    # History (for tracking iterations)
    iteration_history: Annotated[List[Dict], operator.add]
    
    # Final
    final_answer: str
    metadata: Dict


def create_initial_state(query: str, paper_id: str) -> AgentState:
    """
    Create initial state for a new query.
    
    Args:
        query: User's question
        paper_id: Target paper ID
        
    Returns:
        Initial state dictionary
    """
    return {
        "query": query,
        "paper_id": paper_id,
        "needs_retrieval": False,
        "query_type": "",
        "relevant_sections": [],
        "section_confidence": 0.0,
        "retrieved_chunks": [],
        "chunks_used": 0,
        "context": "",
        "total_tokens": 0,
        "sections_covered": [],
        "answer": "",
        "sources": [],
        "confidence": 0.0,
        "evaluation_reasoning": "",
        "issues": [],
        "needs_refinement": False,
        "refinement_iteration": 0,
        "refinement_strategy": "",
        "max_iterations_reached": False,
        "iteration_history": [],
        "final_answer": "",
        "metadata": {}
    }
