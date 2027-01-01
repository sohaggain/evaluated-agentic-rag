"""Settings, read from environment variables that start with RAG_."""

from functools import lru_cache

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    database_url: SecretStr
    admin_token: SecretStr = Field(min_length=16)
    # Which collections a reader's token opens: {"a-long-token": ["public", "handbook"]}
    read_tokens: dict[str, list[str]] = {}

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache: str | None = None

    # Any server with an OpenAI-compatible chat API. Empty: no language model, the best sentence is quoted instead.
    llm_url: str = ""
    llm_model: str = "local"
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: PositiveFloat = 120
    # Extra fields for the request body, for example {"chat_template_kwargs": {"enable_thinking": false}}
    llm_options: dict[str, object] = {}

    candidates: PositiveInt = 50  # from each of the two searches
    rerank_top: PositiveInt = 20  # of the merged list, scored by the cross-encoder
    passages: PositiveInt = 5  # shown to the model after each search
    max_searches: PositiveInt = 6
    ask_seconds: PositiveFloat = 300
    max_concurrent_asks: PositiveInt = 4
    max_document_bytes: PositiveInt = 10_000_000

    @field_validator("read_tokens")
    @classmethod
    def long_enough(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        if any(len(token) < 16 for token in value):
            raise ValueError("every read token needs at least 16 characters")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
