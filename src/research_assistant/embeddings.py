from langchain_ollama import OllamaEmbeddings

from research_assistant.config import Settings


def create_embeddings(
    settings: Settings,
) -> OllamaEmbeddings:
    """Create an embedding client for the local Ollama service; no API key needed."""
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        client_kwargs={"timeout": settings.model_timeout_seconds},
    )
