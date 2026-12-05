import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.vectorstores import VectorStore

from research_assistant.config import Settings
from research_assistant.graph import create_graph
from research_assistant.nodes import ResearchNodes


def test_graph_passes_evidence_to_generation() -> None:
    documents = [
        Document(
            page_content="Retrieval does not guarantee factual correctness.",
            metadata={"source": "research-notes"},
        )
    ]

    store = Mock(spec=VectorStore)
    store.asimilarity_search = AsyncMock(return_value=documents)

    async def generate_answer(prompt):
        human_message = prompt.to_messages()[-1].content

        assert "Does retrieval guarantee correctness?" in human_message
        assert "[1]\nRetrieval does not guarantee" in human_message

        return AIMessage(content="No, it does not [1].")

    model = Mock(spec=BaseChatModel)
    model.ainvoke = AsyncMock(side_effect=generate_answer)

    nodes = ResearchNodes(
        Settings(_env_file=None, retrieval_top_k=3),
        store,
        model,
    )
    graph = create_graph(nodes)

    result = asyncio.run(
        graph.ainvoke(
            {"question": "Does retrieval guarantee correctness?"}
        )
    )

    store.asimilarity_search.assert_awaited_once_with(
        query="Does retrieval guarantee correctness?",
        k=3,
    )
    model.ainvoke.assert_awaited_once()

    assert result["answer"] == "No, it does not [1]."
    assert result["documents"] == documents
    assert result["documents"][0].metadata["source"] == "research-notes"


def test_graph_skips_model_when_retrieval_is_empty() -> None:
    store = Mock(spec=VectorStore)
    store.asimilarity_search = AsyncMock(return_value=[])

    model = Mock(spec=BaseChatModel)
    model.ainvoke = AsyncMock()

    nodes = ResearchNodes(
        Settings(_env_file=None),
        store,
        model,
    )
    graph = create_graph(nodes)

    result = asyncio.run(
        graph.ainvoke({"question": "What does the evidence show?"})
    )

    assert result["documents"] == []
    assert "cannot answer from evidence" in result["answer"]
    model.ainvoke.assert_not_awaited()


def test_graph_limits_context_and_preserves_source_alignment() -> None:
    documents = [
        Document(
            page_content="abcdef",
            metadata={"source": "first.txt"},
        ),
        Document(
            page_content="ghijklmnop",
            metadata={"source": "second.txt"},
        ),
    ]

    store = Mock(spec=VectorStore)
    store.asimilarity_search = AsyncMock(return_value=documents)

    async def generate_answer(prompt):
        human_message = prompt.to_messages()[-1].content
        context = human_message.split("Retrieved context:\n", 1)[1]

        assert context == "[1]\nabcdef\n\n[2]\nghij"
        assert len(context) == 20

        return AIMessage(content="Answer [2].")

    model = Mock(spec=BaseChatModel)
    model.ainvoke = AsyncMock(side_effect=generate_answer)

    nodes = ResearchNodes(
        Settings(_env_file=None, max_context_characters=20),
        store,
        model,
    )

    result = asyncio.run(
        create_graph(nodes).ainvoke({"question": "Question"})
    )

    assert [
        document.page_content for document in result["documents"]
    ] == ["abcdef", "ghij"]
    assert result["documents"][1].metadata["source"] == "second.txt"
    assert documents[1].page_content == "ghijklmnop"
    model.ainvoke.assert_awaited_once()


def test_graph_skips_model_when_context_budget_is_too_small() -> None:
    store = Mock(spec=VectorStore)
    store.asimilarity_search = AsyncMock(
        return_value=[Document(page_content="Evidence")]
    )

    model = Mock(spec=BaseChatModel)
    model.ainvoke = AsyncMock()

    nodes = ResearchNodes(
        Settings(_env_file=None, max_context_characters=4),
        store,
        model,
    )

    result = asyncio.run(
        create_graph(nodes).ainvoke({"question": "Question"})
    )

    assert result["documents"] == []
    assert "No usable evidence fits" in result["answer"]
    model.ainvoke.assert_not_awaited()


def test_graph_does_not_send_whitespace_only_truncated_evidence():
    store = Mock(spec=VectorStore)
    store.asimilarity_search = AsyncMock(
        return_value=[Document(page_content="     Evidence")]
    )
    model = Mock(spec=BaseChatModel)
    model.ainvoke = AsyncMock()
    nodes = ResearchNodes(
        Settings(_env_file=None, max_context_characters=7), store, model,
    )
    result = asyncio.run(create_graph(nodes).ainvoke({"question": "Question"}))
    assert result["documents"] == []
    model.ainvoke.assert_not_awaited()


def test_graph_propagates_provider_failure():
    store = Mock(spec=VectorStore)
    store.asimilarity_search = AsyncMock(return_value=[Document(page_content="Evidence")])
    model = Mock(spec=BaseChatModel)
    model.ainvoke = AsyncMock(side_effect=RuntimeError("provider unavailable"))
    graph = create_graph(ResearchNodes(Settings(_env_file=None), store, model))
    with pytest.raises(RuntimeError, match="provider unavailable"):
        asyncio.run(graph.ainvoke({"question": "Question"}))
