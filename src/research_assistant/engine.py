from collections.abc import Iterable, Sequence

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from research_assistant.config import Settings
from research_assistant.graph import create_graph
from research_assistant.ingestion import ingest_documents
from research_assistant.nodes import ResearchNodes
from research_assistant.state import HISTORY_ANSWER_LIMIT, HISTORY_LIMIT, ConversationTurn, ResearchState


class ResearchEngine:
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        chat_model: BaseChatModel,
    ) -> None:
        self._vector_store = vector_store

        nodes = ResearchNodes(
            settings=settings,
            vector_store=vector_store,
            chat_model=chat_model,
        )
        self._graph = create_graph(nodes)

    async def ask(
        self, question: str, *, history: Sequence[ConversationTurn] = (),
    ) -> ResearchState:
        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        cleaned_question = question.strip()

        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        state = ResearchState(question=cleaned_question)
        if history:
            state["history"] = [
                {
                    "question": turn["question"][:2000],
                    "answer": turn["answer"][:HISTORY_ANSWER_LIMIT],
                }
                for turn in history[-HISTORY_LIMIT:]
            ]
        result = await self._graph.ainvoke(state)

        return ResearchState(
            question=result["question"],
            documents=result["documents"],
            answer=result["answer"],
        )

    async def ingest(
        self,
        documents: Iterable[Document],
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        batch_size: int = 32,
    ) -> int:
        return await ingest_documents(
            documents,
            self._vector_store,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
        )
