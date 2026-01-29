"""
Main LangGraph workflow for Research Paper RAG.
Orchestrates the complete pipeline with refinement loop.
"""
from langgraph.graph import StateGraph, END
from src.orchestration.state import AgentState, create_initial_state
from src.orchestration import nodes
from src.orchestration.refinement import (
    refinement_node,
    should_refine,
    should_retrieve
)


def create_rag_graph():
    """
    Create the complete RAG workflow graph.
    
    Returns:
        Compiled LangGraph
    """
    # Create graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyze_query", nodes.analyze_query_node)
    workflow.add_node("direct_answer", nodes.direct_answer_node)
    workflow.add_node("retrieve_chunks", nodes.retrieve_chunks_node)
    workflow.add_node("assemble_context", nodes.assemble_context_node)
    workflow.add_node("generate_answer", nodes.generate_answer_node)
    workflow.add_node("evaluate_answer", nodes.evaluate_answer_node)
    workflow.add_node("refine", refinement_node)
    workflow.add_node("finalize", nodes.finalize_answer_node)
    
    # Set entry point
    workflow.set_entry_point("analyze_query")
    
    # Add conditional edge after query analysis
    workflow.add_conditional_edges(
        "analyze_query",
        should_retrieve,
        {
            "direct": "direct_answer",
            "retrieve": "retrieve_chunks"
        }
    )
    
    # Direct answer path
    workflow.add_edge("direct_answer", END)
    
    # Retrieval path
    workflow.add_edge("retrieve_chunks", "assemble_context")
    workflow.add_edge("assemble_context", "generate_answer")
    workflow.add_edge("generate_answer", "evaluate_answer")
    
    # Add conditional edge after evaluation
    workflow.add_conditional_edges(
        "evaluate_answer",
        should_refine,
        {
            "refine": "refine",
            "finalize": "finalize"
        }
    )
    
    # Refinement loop back to retrieval
    workflow.add_edge("refine", "retrieve_chunks")
    
    # Finalize and end
    workflow.add_edge("finalize", END)
    
    # Compile graph
    graph = workflow.compile()
    
    return graph


def query_paper(query: str, paper_id: str, verbose: bool = True) -> dict:
    """
    High-level function to query a research paper.
    
    Args:
        query: User's question
        paper_id: Target paper ID
        verbose: Whether to print progress
        
    Returns:
        Dictionary with final answer and metadata
    """
    if verbose:
        print("\n" + "="*60)
        print("RESEARCH PAPER RAG QUERY")
        print("="*60)
        print(f"Query: {query}")
        print(f"Paper ID: {paper_id}")
        print("="*60)
    
    # Create initial state
    initial_state = create_initial_state(query, paper_id)
    
    # Create and run graph
    graph = create_rag_graph()
    final_state = graph.invoke(initial_state)
    
    if verbose:
        print("\n" + "="*60)
        print("QUERY COMPLETE")
        print("="*60)
        print(f"\nAnswer:\n{final_state['final_answer']}")
        print(f"\nConfidence: {final_state.get('confidence', 0.0):.2f}")
        print(f"Iterations: {final_state.get('refinement_iteration', 0)}")
        if final_state.get('sections_covered'):
            print(f"Sections Used: {', '.join(final_state['sections_covered'])}")
        print("="*60 + "\n")
    
    return {
        "answer": final_state["final_answer"],
        "confidence": final_state.get("confidence", 0.0),
        "metadata": final_state.get("metadata", {}),
        "full_state": final_state
    }


def visualize_graph(output_path: str = "graph_visualization.png"):
    """
    Visualize the workflow graph (requires graphviz).
    
    Args:
        output_path: Path to save the visualization
    """
    try:
        from PIL import Image
        import io
        
        graph = create_rag_graph()
        
        # Get mermaid representation
        mermaid = graph.get_graph().draw_mermaid()
        
        print(f"Graph Mermaid Diagram:\n\n{mermaid}\n")
        print(f"You can visualize this at: https://mermaid.live/")
        
        return mermaid
        
    except ImportError:
        print("Visualization requires: pip install pygraphviz pillow")
        return None
