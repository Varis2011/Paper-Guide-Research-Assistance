from langchain_groq import ChatGroq

from research_assistant.config import Settings


def create_chat_model(settings: Settings) -> ChatGroq:
    if settings.groq_api_key is None:
        raise ValueError(
            "Set GROQ_API_KEY before creating the chat model."
        )

    api_key = settings.groq_api_key.get_secret_value()

    if not api_key.strip():
        raise ValueError("GROQ_API_KEY must not be empty.")

    if api_key == "replace_with_your_groq_api_key":
        raise ValueError("Replace the GROQ_API_KEY placeholder.")

    return ChatGroq(
        model=settings.chat_model,
        api_key=api_key,
        timeout=settings.model_timeout_seconds,
        max_tokens=settings.chat_max_tokens,
        max_retries=2,
        default_headers={
            "User-Agent": "research-assistant/0.1.0",
        },
    )
