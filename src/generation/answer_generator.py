"""
Answer generation module.
Generates context-grounded answers using retrieved chunks.
"""
from typing import Dict
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from src.config import settings


class AnswerGenerator:
    """Generates answers grounded in retrieved context."""
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS
        )
    
    def generate_answer(
        self,
        query: str,
        context: str,
        sections_covered: list
    ) -> Dict:
        """
        Generate an answer based on query and context.
        """
        if not context:
            return {
                "answer": "I don't have enough context to answer this question. Please ensure the paper has been ingested.",
                "sources": [],
                "sections_used": []
            }
        
        prompt = self._create_prompt()
        
        try:
            response = self.llm.invoke(
                prompt.format_messages(
                    query=query,
                    context=context,
                    sections=", ".join(sections_covered)
                )
            )
            
            answer = response.content.strip()
            
            return {
                "answer": answer,
                "sources": sections_covered,
                "sections_used": sections_covered,
                "raw_response": response
            }
            
        except Exception as e:
            print(f"✗ Error generating answer: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": [],
                "sections_used": []
            }
    
    def generate_direct_answer(self, query: str) -> Dict:
        """
        Generate direct answer without context (for non-retrieval queries).
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant answering general questions.
            Provide clear, accurate, and concise answers."""),
            ("user", "{query}")
        ])
        
        try:
            response = self.llm.invoke(prompt.format_messages(query=query))
            
            return {
                "answer": response.content.strip(),
                "sources": [],
                "sections_used": [],
                "is_direct": True
            }
        except Exception as e:
            return {
                "answer": f"Error: {str(e)}",
                "sources": [],
                "sections_used": [],
                "is_direct": True
            }
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """Create the answer generation prompt."""
        return ChatPromptTemplate.from_messages([
            ("system", """You are an expert research assistant analyzing academic papers.

Your task is to answer questions based ONLY on the provided context from the research paper.

IMPORTANT RULES:
1. Answer ONLY using information from the provided context
2. If the context doesn't contain enough information, say so clearly
3. Cite specific sections when making claims
4. Be precise and factual - don't add information not in the context
5. If multiple sections are relevant, synthesize information across them
6. Maintain academic tone and accuracy

Available sections in context: {sections}

Context from the paper:
{context}

Now answer the question below based on this context."""),
            ("user", "{query}")
        ])
