"""
LangGraph nodes for the RAG workflow.
Each node represents a step in the pipeline.
"""
from typing import Dict
from src.orchestration.state import AgentState
from src.retrieval.query_analyzer import QueryAnalyzer
from src.retrieval.section_retriever import SectionAwareRetriever
from src.retrieval.context_assembler import ContextAssembler
from src.generation.answer_generator import AnswerGenerator
from src.generation.confidence_evaluator import ConfidenceEvaluator
from src.config import settings


# Initialize components (singleton pattern)
query_analyzer = QueryAnalyzer()
retriever = SectionAwareRetriever()
context_assembler = ContextAssembler()
answer_generator = AnswerGenerator()
confidence_evaluator = ConfidenceEvaluator()


def analyze_query_node(state: AgentState) -> Dict:
    """
    Node 1: Analyze query to determine if retrieval is needed.
    """
    print("\n" + "="*60)
    print("NODE: Analyze Query")
    print("="*60)
    
    analysis = query_analyzer.analyze_query(state["query"])
    
    print(f"Needs Retrieval: {analysis['needs_retrieval']}")
    print(f"Query Type: {analysis['query_type']}")
    
    if analysis["needs_retrieval"]:
        print(f"Relevant Sections: {analysis['relevant_sections']}")
    
    return {
        "needs_retrieval": analysis["needs_retrieval"],
        "query_type": analysis["query_type"],
        "relevant_sections": analysis.get("relevant_sections", []),
        "section_confidence": analysis.get("section_confidence", 0.0)
    }


def direct_answer_node(state: AgentState) -> Dict:
    """
    Node 2a: Generate direct answer without retrieval.
    """
    print("\n" + "="*60)
    print("NODE: Direct Answer (No Retrieval)")
    print("="*60)
    
    result = answer_generator.generate_direct_answer(state["query"])
    
    return {
        "answer": result["answer"],
        "final_answer": result["answer"],
        "confidence": 1.0,
        "metadata": {
            "query_type": "direct",
            "retrieval_used": False
        }
    }


def retrieve_chunks_node(state: AgentState) -> Dict:
    """
    Node 2b: Retrieve relevant chunks from vector store.
    """
    print("\n" + "="*60)
    print("NODE: Retrieve Chunks")
    print("="*60)
    
    # Determine k based on refinement iteration
    k = settings.TOP_K_CHUNKS
    if state["refinement_iteration"] > 0:
        # Increase k for refinement
        k = min(k + (state["refinement_iteration"] * 2), 15)
    
    chunks = retriever.retrieve(
        query=state["query"],
        paper_id=state["paper_id"],
        sections=state["relevant_sections"] if state["relevant_sections"] else None,
        k=k
    )
    
    # Convert to serializable format
    chunk_dicts = [
        {
            "content": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in chunks
    ]
    
    return {
        "retrieved_chunks": chunk_dicts
    }


def assemble_context_node(state: AgentState) -> Dict:
    """
    Node 3: Assemble context from retrieved chunks.
    """
    print("\n" + "="*60)
    print("NODE: Assemble Context")
    print("="*60)
    
    # Convert back to Document objects
    from langchain_core.documents import Document
    chunks = [
        Document(page_content=c["content"], metadata=c["metadata"])
        for c in state["retrieved_chunks"]
    ]
    
    assembled = context_assembler.assemble_context(
        chunks=chunks,
        query=state["query"]
    )
    
    print(f"Context assembled: {assembled['chunks_used']} chunks, {assembled['total_tokens']} tokens")
    print(f"Sections covered: {assembled['sections_covered']}")
    
    return {
        "context": assembled["context"],
        "chunks_used": assembled["chunks_used"],
        "total_tokens": assembled["total_tokens"],
        "sections_covered": assembled["sections_covered"]
    }


def generate_answer_node(state: AgentState) -> Dict:
    """
    Node 4: Generate answer from context.
    """
    print("\n" + "="*60)
    print("NODE: Generate Answer")
    print("="*60)
    
    result = answer_generator.generate_answer(
        query=state["query"],
        context=state["context"],
        sections_covered=state["sections_covered"]
    )
    
    print(f"Answer generated ({len(result['answer'])} chars)")
    
    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }


def evaluate_answer_node(state: AgentState) -> Dict:
    """
    Node 5: Evaluate answer confidence.
    """
    print("\n" + "="*60)
    print("NODE: Evaluate Answer")
    print("="*60)
    
    evaluation = confidence_evaluator.evaluate_answer(
        query=state["query"],
        answer=state["answer"],
        context=state["context"]
    )
    
    print(f"Confidence: {evaluation['confidence']:.2f}")
    print(f"Needs Refinement: {evaluation['needs_refinement']}")
    if evaluation["issues"]:
        print(f"Issues: {evaluation['issues']}")
    
    # Determine refinement strategy
    strategy = ""
    if evaluation["needs_refinement"]:
        strategy = confidence_evaluator.suggest_refinement_strategy(
            evaluation["issues"]
        )
        print(f"Refinement Strategy: {strategy}")
    
    # Record iteration history
    iteration_record = {
        "iteration": state["refinement_iteration"],
        "confidence": evaluation["confidence"],
        "answer": state["answer"],
        "sections": state["sections_covered"]
    }
    
    return {
        "confidence": evaluation["confidence"],
        "evaluation_reasoning": evaluation["reasoning"],
        "issues": evaluation["issues"],
        "needs_refinement": evaluation["needs_refinement"],
        "refinement_strategy": strategy,
        "iteration_history": [iteration_record]
    }


def finalize_answer_node(state: AgentState) -> Dict:
    """
    Node 6: Finalize answer and prepare metadata.
    """
    print("\n" + "="*60)
    print("NODE: Finalize Answer")
    print("="*60)
    
    metadata = {
        "query": state["query"],
        "paper_id": state["paper_id"],
        "confidence": state["confidence"],
        "sections_used": state["sections_covered"],
        "chunks_used": state["chunks_used"],
        "total_tokens": state["total_tokens"],
        "refinement_iterations": state["refinement_iteration"],
        "evaluation_reasoning": state["evaluation_reasoning"]
    }
    
    print(f"✓ Final confidence: {state['confidence']:.2f}")
    print(f"✓ Refinement iterations: {state['refinement_iteration']}")
    
    return {
        "final_answer": state["answer"],
        "metadata": metadata
    }
