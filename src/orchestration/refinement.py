"""
Refinement module for iterative improvement of answers.
"""
from typing import Dict
from src.orchestration.state import AgentState
from src.retrieval.section_retriever import SectionAwareRetriever
from src.config import settings


retriever = SectionAwareRetriever()


def refinement_node(state: AgentState) -> Dict:
    """
    Node for refinement: adjusts retrieval parameters and tries again.
    """
    print("\n" + "="*60)
    print("NODE: Refinement")
    print("="*60)
    
    current_iteration = state["refinement_iteration"] + 1
    strategy = state["refinement_strategy"]
    
    print(f"Iteration: {current_iteration}/{settings.MAX_REFINEMENT_ITERATIONS}")
    print(f"Strategy: {strategy}")
    
    # Check max iterations
    if current_iteration >= settings.MAX_REFINEMENT_ITERATIONS:
        print("⚠ Max refinement iterations reached")
        return {
            "refinement_iteration": current_iteration,
            "max_iterations_reached": True
        }
    
    # Apply refinement strategy
    updates = {}
    
    if strategy == "expand_sections":
        # Expand to adjacent sections
        print("🔄 Expanding to adjacent sections...")
        expanded_chunks = retriever.expand_retrieval(
            query=state["query"],
            paper_id=state["paper_id"],
            current_sections=state["relevant_sections"],
            expansion_strategy="adjacent"
        )
        
        # Add to existing chunks
        existing_chunks = state["retrieved_chunks"]
        new_chunk_dicts = [
            {"content": c.page_content, "metadata": c.metadata}
            for c in expanded_chunks
        ]
        
        updates["retrieved_chunks"] = existing_chunks + new_chunk_dicts
        
    elif strategy == "increase_k":
        # Already handled in retrieve_chunks_node through iteration count
        print("🔄 Will retrieve more chunks in next iteration...")
        
    elif strategy == "refine_query":
        # Could implement query expansion/refinement here
        print("🔄 Maintaining current query...")
    
    updates["refinement_iteration"] = current_iteration
    updates["max_iterations_reached"] = False
    
    return updates


def should_refine(state: AgentState) -> str:
    """
    Conditional edge: determine if refinement is needed.
    
    Returns:
        "refine" or "finalize"
    """
    # Don't refine if max iterations reached
    if state.get("max_iterations_reached", False):
        print("\n→ Decision: FINALIZE (max iterations)")
        return "finalize"
    
    # Don't refine if confidence is high
    if not state.get("needs_refinement", False):
        print(f"\n→ Decision: FINALIZE (confidence {state['confidence']:.2f} ≥ threshold)")
        return "finalize"
    
    # Refine if confidence is low and iterations remain
    if state["refinement_iteration"] < settings.MAX_REFINEMENT_ITERATIONS:
        print(f"\n→ Decision: REFINE (confidence {state['confidence']:.2f} < threshold)")
        return "refine"
    
    print("\n→ Decision: FINALIZE (fallback)")
    return "finalize"


def should_retrieve(state: AgentState) -> str:
    """
    Conditional edge: determine if retrieval is needed.
    
    Returns:
        "retrieve" or "direct"
    """
    if state["needs_retrieval"]:
        print("\n→ Decision: RETRIEVE")
        return "retrieve"
    else:
        print("\n→ Decision: DIRECT ANSWER")
        return "direct"
