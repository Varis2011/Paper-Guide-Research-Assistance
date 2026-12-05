from typing import NotRequired, TypedDict

from langchain_core.documents import Document


HISTORY_LIMIT = 3
HISTORY_ANSWER_LIMIT = 2000


class ConversationTurn(TypedDict):
    question: str
    answer: str


class ResearchState(TypedDict):
    question: str
    history: NotRequired[list[ConversationTurn]]
    standalone_question: NotRequired[str]
    documents: NotRequired[list[Document]]
    answer: NotRequired[str]
