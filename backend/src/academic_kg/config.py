from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: SecretStr | None = None
    llm_model: str = "deepseek-v4-pro"
    llm_response_format: Literal["json_object", "json_schema"] = "json_object"
    llm_timeout_seconds: float = 60.0

    embedding_enabled: bool = False
    embedding_base_url: str = "https://api.chatanywhere.tech/v1"
    embedding_api_key: SecretStr | None = Field(default=None, validate_default=True)
    embedding_model: str = "text-embedding-3-small"
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    embedding_similarity_threshold: float = Field(
        default=0.86,
        ge=0,
        le=1,
    )

    semantic_scholar_api_key: str | None = None
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "academic-kg-local"
    graph_backend: Literal["memory", "neo4j"] = "memory"
    backend_cors_origins: str = "http://localhost:5173"
    sample_data_path: Path | None = None

    def __init__(self, **values: object) -> None:
        sanitized_error: ValidationError | None = None
        try:
            super().__init__(**values)
        except ValidationError as error:
            sanitized_error = ValidationError.from_exception_data(
                error.title,
                error.errors(include_input=False),
            )
        if sanitized_error is not None:
            raise sanitized_error

    @field_validator("embedding_api_key")
    @classmethod
    def enabled_embeddings_have_credentials(
        cls,
        api_key: SecretStr | None,
        info: ValidationInfo,
    ) -> SecretStr | None:
        if (
            info.data.get("embedding_enabled", False)
            and (api_key is None or not api_key.get_secret_value().strip())
        ):
            raise ValueError(
                "EMBEDDING_API_KEY is required when EMBEDDING_ENABLED=true"
            )
        return api_key

    @field_validator("sample_data_path")
    @classmethod
    def sample_data_path_is_absolute(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("SAMPLE_DATA_PATH must be an absolute path")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
