"""
Section detection module using hybrid approach:
- Rule-based canonical keyword matching
- LLM semantic inference for low confidence cases (Groq)
"""

import re
from typing import List, Tuple

from langchain_core.documents import Document
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import settings


# -----------------------------
# Section Data Structure
# -----------------------------
class Section:
    """Represents a detected section in the paper."""

    def __init__(
        self,
        title: str,
        content: str,
        canonical_name: str,
        confidence: float,
        start_idx: int,
        end_idx: int,
    ):
        self.title = title
        self.content = content
        self.canonical_name = canonical_name
        self.confidence = confidence
        self.start_idx = start_idx
        self.end_idx = end_idx

    def __repr__(self):
        return f"Section(canonical={self.canonical_name}, confidence={self.confidence:.2f})"


# -----------------------------
# Section Detector
# -----------------------------
class SectionDetector:
    """Detects sections in research papers using a hybrid approach."""

    def __init__(self):
        self.llm = ChatGroq(
            model=settings.LLM_MODEL,        # e.g. "llama-3.1-70b-versatile"
            temperature=settings.LLM_TEMPERATURE,
            api_key=settings.GROQ_API_KEY,
        )
        self.canonical_sections = settings.CANONICAL_SECTIONS

    # -------------------------
    # Public API
    # -------------------------
    def detect_sections(self, document: Document) -> List[Section]:
        """
        Detect all sections in the document.
        """
        text = document.page_content

        # Step 1: Rule-based detection
        raw_sections = self._rule_based_detection(text)

        sections: List[Section] = []

        # Step 2 + 3: Canonical mapping + LLM correction
        for title, content, start_idx, end_idx in raw_sections:
            canonical, confidence = self._map_to_canonical(title, content)

            if confidence < settings.SECTION_CONFIDENCE_THRESHOLD:
                canonical, confidence = self._llm_correction(title, content)

            sections.append(
                Section(
                    title=title,
                    content=content,
                    canonical_name=canonical,
                    confidence=confidence,
                    start_idx=start_idx,
                    end_idx=end_idx,
                )
            )

        print(f"✓ Detected {len(sections)} sections")
        for sec in sections:
            print(f"  - {sec.canonical_name} (confidence: {sec.confidence:.2f})")

        return sections

    # -------------------------
    # Rule-Based Detection
    # -------------------------
    def _rule_based_detection(self, text: str) -> List[Tuple[str, str, int, int]]:
        """
        Detect section boundaries using regex rules.
        """
        patterns = [
            r"\n\s*([A-Z][A-Za-z\s&-]{2,50})\s*\n",
            r"\n\s*(\d+\.?\s+[A-Z][A-Za-z\s&-]{2,50})\s*\n",
            r"\n\s*([IVX]+\.?\s+[A-Z][A-Za-z\s&-]{2,50})\s*\n",
        ]

        matches = []
        for pattern in patterns:
            for m in re.finditer(pattern, text):
                matches.append((m.start(), m.end(), m.group(1).strip()))

        matches.sort(key=lambda x: x[0])

        # Remove overlaps
        unique = []
        last_end = -1
        for start, end, title in matches:
            if start > last_end:
                unique.append((start, end, title))
                last_end = end

        sections = []
        for i, (start, end, title) in enumerate(unique):
            content_start = end
            content_end = unique[i + 1][0] if i + 1 < len(unique) else len(text)
            content = text[content_start:content_end].strip()

            if len(content) > 50:
                sections.append((title, content, start, content_end))

        return sections

    # -------------------------
    # Canonical Mapping
    # -------------------------
    def _map_to_canonical(self, title: str, content: str) -> Tuple[str, float]:
        title_clean = title.lower()
        title_clean = re.sub(r"^\d+\.?\s*", "", title_clean)
        title_clean = re.sub(r"^[ivx]+\.?\s*", "", title_clean)

        for canonical in self.canonical_sections:
            c = canonical.lower()

            if c == title_clean:
                return canonical, 1.0
            if c in title_clean or title_clean in c:
                return canonical, 0.9
            if self._fuzzy_match(c, title_clean):
                return canonical, 0.8

        # Content hint
        content_lower = content[:500].lower()
        for canonical in self.canonical_sections:
            if canonical.lower() in content_lower:
                return canonical, 0.6

        return "Other", 0.3

    def _fuzzy_match(self, s1: str, s2: str) -> bool:
        if abs(len(s1) - len(s2)) > 5:
            return False
        common = sum(1 for a, b in zip(s1, s2) if a == b)
        return common / max(len(s1), len(s2)) > 0.7

    # -------------------------
    # Groq LLM Correction
    # -------------------------
    def _llm_correction(self, title: str, content: str) -> Tuple[str, float]:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an expert at analyzing research papers.
Given a section title and content preview, determine the canonical section.

Canonical sections:
{canonical_sections}

Respond exactly in this format:
SECTION: <canonical_section_name>
CONFIDENCE: <0.0-1.0>
REASONING: <short explanation>""",
                ),
                (
                    "user",
                    """Section Title: {title}

Content Preview:
{content}""",
                ),
            ]
        )

        response = self.llm.invoke(
            prompt.format_messages(
                canonical_sections=", ".join(self.canonical_sections),
                title=title,
                content=content[:500],
            )
        )

        text = response.content

        section_match = re.search(r"SECTION:\s*(.+)", text)
        confidence_match = re.search(r"CONFIDENCE:\s*([\d.]+)", text)

        if section_match and confidence_match:
            canonical = section_match.group(1).strip()
            confidence = float(confidence_match.group(1))

            if canonical not in self.canonical_sections:
                canonical = self._find_closest_canonical(canonical)

            return canonical, min(confidence, 0.95)

        return "Other", 0.5

    def _find_closest_canonical(self, name: str) -> str:
        name_lower = name.lower()
        for canonical in self.canonical_sections:
            if canonical.lower() in name_lower or name_lower in canonical.lower():
                return canonical
        return "Other"
