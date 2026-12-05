from unittest.mock import patch

from research_assistant.config import Settings
from research_assistant.embeddings import create_embeddings


def test_local_embeddings_need_no_api_credentials():
    settings = Settings(_env_file=None, model_timeout_seconds=45)
    assert settings.groq_api_key is None
    with patch("research_assistant.embeddings.OllamaEmbeddings") as constructor:
        result = create_embeddings(settings)
        constructor.assert_called_once_with(
            model="bge-m3", base_url="http://127.0.0.1:11434",
            client_kwargs={"timeout": 45.0},
        )
        assert result is constructor.return_value


def test_local_embedding_configuration_can_be_overridden():
    settings = Settings(_env_file=None, embedding_model="other-model", ollama_base_url="http://localhost:12345")
    with patch("research_assistant.embeddings.OllamaEmbeddings") as constructor:
        create_embeddings(settings)
        assert constructor.call_args.kwargs["model"] == "other-model"
        assert constructor.call_args.kwargs["base_url"] == "http://localhost:12345"
