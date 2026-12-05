import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.vectorstores import InMemoryVectorStore

from research_assistant.config import Settings
from research_assistant.engine import ResearchEngine


class TopicEmbeddings(Embeddings):
    """Controlled test vectors, not a model or a quality benchmark."""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if "solar" in text.lower() else [0.0, 1.0]


def test_engine_ingests_and_retrieves_without_hosted_services():
    async def scenario():
        store = InMemoryVectorStore(TopicEmbeddings())
        model = Mock()

        async def answer(prompt):
            context = prompt.to_messages()[-1].content.split("Retrieved context:\n", 1)[1]
            assert "Solar panels" in context
            assert "Wind turbines" not in context
            return AIMessage(content=[{"type": "text", "text": "Solar panels use sunlight [1]."}])

        model.ainvoke = AsyncMock(side_effect=answer)
        engine = ResearchEngine(
            Settings(_env_file=None, retrieval_top_k=1), store, model,
        )
        count = await engine.ingest([
            Document(page_content="Solar panels use sunlight.", metadata={"source": "solar.txt"}),
            Document(page_content="Wind turbines use moving air.", metadata={"source": "wind.txt"}),
        ])
        assert count == 2
        result = await engine.ask("  How do solar panels work?  ")
        assert result["question"] == "How do solar panels work?"
        assert result["documents"][0].metadata["source"] == "solar.txt"
        assert result["answer"] == "Solar panels use sunlight [1]."

    asyncio.run(scenario())


@pytest.mark.parametrize("question,error", [(None, TypeError), (123, TypeError), ("", ValueError), (" \n", ValueError)])
def test_engine_rejects_invalid_questions_before_search(question, error):
    store = Mock()
    store.asimilarity_search = AsyncMock()
    model = Mock()
    model.ainvoke = AsyncMock()
    engine = ResearchEngine(Settings(_env_file=None), store, model)
    with pytest.raises(error):
        asyncio.run(engine.ask(question))
    store.asimilarity_search.assert_not_awaited()
    model.ainvoke.assert_not_awaited()
