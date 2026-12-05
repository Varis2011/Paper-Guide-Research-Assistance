from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RESEARCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    retrieval_top_k: int = Field(default=5, ge=1, le=50)

    max_context_characters: int = Field(
        default=12_000,
        ge=1,
        le=100_000,
    )

    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="GROQ_API_KEY",
    )

    chat_model: str = Field(
        default="openai/gpt-oss-20b",
        min_length=1,
    )

    embedding_model: str = Field(
        default="bge-m3",
        min_length=1,
    )

    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        min_length=1,
    )

    model_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=300,
    )
    chat_max_tokens: int = Field(
        default=1024,
        ge=1,
        le=8192,
    )
