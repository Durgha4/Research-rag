"""
Confidence evaluation module.
Evaluates answer quality and confidence to determine if refinement is needed.
"""
import re
from typing import Dict, Tuple
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from src.config import settings


class ConfidenceEvaluator:
    """Evaluates answer confidence and quality."""
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.LLM_MODEL,
            temperature=0.0
        )
        self.threshold = settings.ANSWER_CONFIDENCE_THRESHOLD
    
    def evaluate_answer(
        self,
        query: str,
        answer: str,
        context: str
    ) -> Dict:
        """
        Evaluate answer confidence and quality.
        """
        confidence, reasoning, issues = self._llm_evaluate(query, answer, context)
        
        needs_refinement = confidence < self.threshold
        
        return {
            "confidence": confidence,
            "reasoning": reasoning,
            "issues": issues,
            "needs_refinement": needs_refinement,
            "passes_threshold": confidence >= self.threshold
        }
    
    def _llm_evaluate(
        self,
        query: str,
        answer: str,
        context: str
    ) -> Tuple[float, str, list]:
        """
        Use LLM to evaluate answer quality.
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are evaluating the quality of an answer generated from a research paper.

Evaluate based on these criteria:
1. RELEVANCE: Does the answer address the question?
2. COMPLETENESS: Is the answer thorough enough?
3. ACCURACY: Is the answer faithful to the context?
4. CLARITY: Is the answer clear and well-structured?
5. CONTEXT_USAGE: Does it effectively use the provided context?

Respond in this format:
CONFIDENCE: <0.0-1.0>
REASONING: <brief explanation>
ISSUES: <comma-separated list of any issues, or "None">

Confidence scale:
- 0.9-1.0: Excellent answer, fully addresses query
- 0.7-0.9: Good answer, minor gaps or improvements possible
- 0.5-0.7: Adequate answer, but needs refinement
- 0.0-0.5: Poor answer, major issues"""),
            ("user", """Question: {query}

Context Provided:
{context}

Generated Answer:
{answer}

Evaluate this answer:""")
        ])
        
        try:
            response = self.llm.invoke(
                prompt.format_messages(
                    query=query,
                    answer=answer,
                    context=context[:2000]
                )
            )
            
            text = response.content
            
            confidence_match = re.search(r'CONFIDENCE:\s*([\d.]+)', text)
            reasoning_match = re.search(r'REASONING:\s*([^\n]+)', text)
            issues_match = re.search(r'ISSUES:\s*([^\n]+)', text)
            
            confidence = float(confidence_match.group(1)) if confidence_match else 0.5
            reasoning = reasoning_match.group(1).strip() if reasoning_match else "Evaluation completed"
            issues_str = issues_match.group(1).strip() if issues_match else "None"
            
            if issues_str.lower() == "none":
                issues = []
            else:
                issues = [i.strip() for i in issues_str.split(',')]
            
            return confidence, reasoning, issues
            
        except Exception as e:
            print(f"⚠ Evaluation error: {e}")
            return 0.5, "Evaluation failed", ["Evaluation error"]
    
    def suggest_refinement_strategy(self, issues: list) -> str:
        """
        Suggest refinement strategy based on identified issues.
        """
        if not issues:
            return "none"
        
        issues_lower = [i.lower() for i in issues]
        
        if any("incomplete" in i or "missing" in i for i in issues_lower):
            return "expand_sections"
        
        if any("context" in i or "information" in i for i in issues_lower):
            return "increase_k"
        
        if any("relevance" in i or "off-topic" in i for i in issues_lower):
            return "refine_query"
        
        return "expand_sections"
