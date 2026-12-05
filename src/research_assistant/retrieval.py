from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from research_assistant.config import Settings


async def retrieve_documents(
    question: str,
    vector_store: VectorStore,
    settings: Settings,
) -> list[Document]:
    cleaned_question = question.strip()

    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    return await vector_store.asimilarity_search(
        query=cleaned_question,
        k=settings.retrieval_top_k,
    )
