import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from research_assistant.ingestion import ingest_documents


def test_ingestion_batches_and_preserves_source_offsets():
    store = Mock(spec=VectorStore)
    store.aadd_documents = AsyncMock()
    text = "abcdefghijklmnopqrstuvwxyz"
    document = Document(page_content=text, metadata={"source": "notes.txt"})
    count = asyncio.run(ingest_documents(
        iter([document]), store, chunk_size=10, chunk_overlap=0, batch_size=2,
    ))
    batches = [call.args[0] for call in store.aadd_documents.await_args_list]
    assert count == 3
    assert [len(batch) for batch in batches] == [2, 1]
    chunks = [chunk for batch in batches for chunk in batch]
    assert "".join(chunk.page_content for chunk in chunks) == text
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        assert text[start:start + len(chunk.page_content)] == chunk.page_content
        assert chunk.metadata["source"] == "notes.txt"
    assert document.metadata == {"source": "notes.txt"}


def test_ingestion_stops_after_write_failure():
    store = Mock(spec=VectorStore)
    store.aadd_documents = AsyncMock(side_effect=[[], RuntimeError("write failed")])
    with pytest.raises(RuntimeError, match="write failed"):
        asyncio.run(ingest_documents(
            [Document(page_content="abcdefghijklmnopqrstuvwxyz")],
            store, chunk_size=5, chunk_overlap=0, batch_size=1,
        ))
    assert store.aadd_documents.await_count == 2


def test_empty_ingestion_does_not_write():
    store = Mock(spec=VectorStore)
    store.aadd_documents = AsyncMock()
    assert asyncio.run(ingest_documents([], store)) == 0
    store.aadd_documents.assert_not_awaited()
