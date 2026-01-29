from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # =========================
    # LLM Configuration
    # =========================
    LLM_MODEL: str = Field(default="llama-3.3-70b-versatile")
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 2000

    # =========================
    # Embedding Configuration
    # =========================
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # =========================
    # Chunking
    # =========================
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # =========================
    # Vector Store
    # =========================
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "research_papers"

    CHROMA_COLLECTION_NAME: str = "research_papers"

    # =========================
    # Section Detection or General
    # =========================
    # Detected based on usage in section_detector.py
    CANONICAL_SECTIONS: list[str] = [
        "Abstract",
        "Introduction",
        "Related Work",
        "Methodology",
        "Experiments",
        "Results",
        "Discussion",
        "Conclusion",
        "References",
        "Other"
    ]
    
    GROQ_API_KEY: str = Field(..., env='GROQ_API_KEY')
    
    # Other missing fields from .env.example
    MIN_CHUNK_SIZE: int = 100
    SECTION_CONFIDENCE_THRESHOLD: float = 0.7
    TOP_K_CHUNKS: int = 5
    MAX_CONTEXT_TOKENS: int = 4000
    RELEVANCE_THRESHOLD: float = 0.6
    ANSWER_CONFIDENCE_THRESHOLD: float = 0.75
    MAX_REFINEMENT_ITERATIONS: int = 3
    MAX_GRAPH_ITERATIONS: int = 10
    ENABLE_LOGGING: bool = True

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
