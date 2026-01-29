"""
Query analysis module.
Maps user queries to relevant sections and determines if retrieval is needed.
"""

import re
from typing import List, Dict, Tuple

from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import settings


class QueryAnalyzer:
    """Analyzes queries to determine retrieval strategy."""

    def __init__(self):
        self.llm = ChatGroq(
            model=settings.LLM_MODEL,          # e.g. "llama-3.1-70b-versatile"
            temperature=settings.LLM_TEMPERATURE,
            api_key=settings.GROQ_API_KEY,
        )

    # -------------------------
    # Public API
    # -------------------------
    def analyze_query(self, query: str) -> Dict:
        """
        Analyze query to determine retrieval needs and relevant sections.
        """
        needs_retrieval = self._needs_retrieval(query)

        if not needs_retrieval:
            return {
                "needs_retrieval": False,
                "query_type": "general",
                "relevant_sections": [],
                "reasoning": "Query can be answered without document retrieval",
            }

        relevant_sections, confidence = self._map_to_sections(query)

        return {
            "needs_retrieval": True,
            "query_type": "document_specific",
            "relevant_sections": relevant_sections,
            "section_confidence": confidence,
            "reasoning": (
                f"Query requires information from sections: "
                f"{', '.join(relevant_sections)}"
            ),
        }

    # -------------------------
    # Retrieval Decision
    # -------------------------
    def _needs_retrieval(self, query: str) -> bool:
        """
        Determine if query needs document retrieval.
        """
        doc_keywords = [
            "paper",
            "research",
            "study",
            "article",
            "document",
            "author",
            "methodology",
            "results",
            "conclusion",
            "experiment",
            "data",
            "findings",
            "according to",
            "what does",
            "how does",
            "summarize",
            "explain the",
        ]

        query_lower = query.lower()

        if any(keyword in query_lower for keyword in doc_keywords):
            return True

        # Ambiguous → ask LLM
        return self._llm_needs_retrieval(query)

    def _llm_needs_retrieval(self, query: str) -> bool:
        """Use Groq LLM to determine if retrieval is needed."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are analyzing whether a question requires retrieving
information from a research paper.

Answer YES if the question:
- Asks about specific content, findings, or methods in a paper
- Requires factual information from a document
- References a study or research

Answer NO if the question:
- Is general knowledge
- Can be answered without the paper
- Is conversational

Respond with only: YES or NO""",
                ),
                ("user", "{query}"),
            ]
        )

        try:
            response = self.llm.invoke(
                prompt.format_messages(query=query)
            )
            return "YES" in response.content.strip().upper()
        except Exception:
            # Fail-safe: assume retrieval is needed
            return True

    # -------------------------
    # Section Mapping
    # -------------------------
    def _map_to_sections(self, query: str) -> Tuple[List[str], float]:
        """
        Map query to relevant sections using rules + LLM.
        """
        query_lower = query.lower()

        section_keywords = {
            "Abstract": ["abstract", "summary", "overview", "brief"],
            "Introduction": ["introduction", "background", "motivation", "problem"],
            "Methodology": ["methodology", "method", "approach", "technique", "algorithm", "how"],
            "Results": ["results", "findings", "outcomes", "performance", "accuracy"],
            "Discussion": ["discussion", "analysis", "interpretation", "implications"],
            "Conclusion": ["conclusion", "future work", "limitations"],
            "Related Work": ["related work", "prior work", "previous", "literature"],
        }

        matched_sections = []
        for section, keywords in section_keywords.items():
            if any(kw in query_lower for kw in keywords):
                matched_sections.append(section)

        if matched_sections:
            return matched_sections, 0.8

        # Semantic mapping fallback
        return self._llm_map_sections(query)

    def _llm_map_sections(self, query: str) -> Tuple[List[str], float]:
        """Use Groq LLM to map query to canonical sections."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are determining which sections of a research paper
are most relevant to answer a question.

Available sections:
{sections}

Respond in this format:
SECTIONS: <comma-separated list>
CONFIDENCE: <0.0-1.0>
REASONING: <short explanation>

If broad → multiple sections.
If specific → 1–2 sections.""",
                ),
                ("user", "{query}"),
            ]
        )

        try:
            response = self.llm.invoke(
                prompt.format_messages(
                    sections=", ".join(settings.CANONICAL_SECTIONS),
                    query=query,
                )
            )

            text = response.content

            sections_match = re.search(r"SECTIONS:\s*([^\n]+)", text)
            confidence_match = re.search(r"CONFIDENCE:\s*([\d.]+)", text)

            if sections_match:
                sections = [
                    s.strip()
                    for s in sections_match.group(1).split(",")
                ]

                valid_sections = [
                    s for s in sections
                    if s in settings.CANONICAL_SECTIONS
                ]

                confidence = (
                    float(confidence_match.group(1))
                    if confidence_match
                    else 0.7
                )

                if valid_sections:
                    return valid_sections, confidence

            return settings.CANONICAL_SECTIONS[:5], 0.5

        except Exception as e:
            print(f"⚠ LLM section mapping error: {e}")
            return [
                "Abstract",
                "Introduction",
                "Methodology",
                "Results",
                "Conclusion",
            ], 0.5
