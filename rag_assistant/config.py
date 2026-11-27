"""Central settings. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Where your source documents live (PDF, TXT, MD).
    docs_dir: str = os.getenv("DOCS_DIR", "data/sample_docs")
    # Where Chroma saves the vector database on disk.
    chroma_dir: str = os.getenv("CHROMA_DIR", "chroma_db")
    collection: str = os.getenv("CHROMA_COLLECTION", "docs")

    # Hugging Face sentence-transformers model used to turn text into vectors.
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Local LLM served by Ollama (https://ollama.com).
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Chunking: documents are cut into overlapping pieces before embedding.
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    # Retrieval / agent loop.
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_rewrites: int = int(os.getenv("MAX_REWRITES", "2"))


settings = Settings()


def get_embeddings():
    """Hugging Face embeddings (runs locally on CPU, no API key)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def get_llm():
    """Chat model served by a local Ollama instance."""
    from langchain_ollama import ChatOllama

    return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)
