import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from research_assistant.config import Settings
from research_assistant.prompts import FOLLOW_UP_PROMPT, RESEARCH_PROMPT
from research_assistant.retrieval import retrieve_documents
from research_assistant.state import ResearchState


class ResearchNodes:
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        chat_model: BaseChatModel,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.chat_model = chat_model

    async def resolve_follow_up(self, state: ResearchState) -> dict[str, str]:
        prompt = FOLLOW_UP_PROMPT.invoke({
            "conversation": json.dumps({
                "history": state["history"],
                "current_question": state["question"],
            }, ensure_ascii=False),
        })
        response = await self.chat_model.ainvoke(prompt)
        return {"standalone_question": response.text.strip() or state["question"]}

    async def retrieve(self, state: ResearchState) -> ResearchState:
        documents = await retrieve_documents(
            state.get("standalone_question", state["question"]),
            self.vector_store,
            self.settings,
        )

        return {
            "question": state["question"],
            "documents": documents,
        }

    async def generate(self, state: ResearchState) -> ResearchState:
        documents = state["documents"]

        if not documents:
            return {
                "question": state["question"],
                "answer": (
                    "No relevant passages were retrieved from the "
                    "indexed documents, so I cannot answer from evidence."
                ),
            }

        selected_documents = []
        context_parts = []
        used_characters = 0

        for document in documents:
            if not document.page_content.strip():
                continue

            label = f"[{len(selected_documents) + 1}]\n"
            separator_length = 2 if context_parts else 0
            available_characters = (
                self.settings.max_context_characters
                - used_characters
                - separator_length
                - len(label)
            )

            if available_characters <= 0:
                break

            passage = document.page_content[:available_characters]
            if not passage.strip():
                break

            selected_documents.append(
                document.model_copy(
                    update={"page_content": passage}
                )
            )
            context_parts.append(label + passage)
            used_characters += (
                separator_length + len(label) + len(passage)
            )

            if len(passage) < len(document.page_content):
                break

        if not selected_documents:
            return {
                "question": state["question"],
                "documents": [],
                "answer": (
                    "No usable evidence fits within the configured "
                    "context budget."
                ),
            }

        context = "\n\n".join(context_parts)

        prompt = RESEARCH_PROMPT.invoke(
            {
                "question": state.get("standalone_question", state["question"]),
                "context": context,
            }
        )

        response = await self.chat_model.ainvoke(prompt)

        answer = response.text

        if not answer.strip():
            raise ValueError("The chat model returned an empty answer.")

        return {
            "question": state["question"],
            "answer": answer,
            "documents": selected_documents,
        }
