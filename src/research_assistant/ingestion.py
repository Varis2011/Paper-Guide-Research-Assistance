from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


async def ingest_documents(
    documents: Iterable[Document],
    vector_store: VectorStore,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    batch_size: int = 32,
) -> int:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "chunk_overlap must be nonnegative and smaller than chunk_size."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    batch: list[Document] = []
    stored_count = 0

    for document in documents:
        chunks = splitter.split_documents([document])

        for chunk in chunks:
            if not chunk.page_content.strip():
                continue

            batch.append(chunk)

            if len(batch) == batch_size:
                await vector_store.aadd_documents(batch)
                stored_count += len(batch)
                batch = []

    if batch:
        await vector_store.aadd_documents(batch)
        stored_count += len(batch)

    return stored_count
