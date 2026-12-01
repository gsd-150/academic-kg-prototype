"""OpenAI-compatible embedding client with per-instance validated-vector caching."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from academic_kg.config import Settings


class MissingEmbeddingCredentialError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingUsage:
    prompt_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class EmbeddingFailureAttempt:
    provider: str
    model: str
    usage: EmbeddingUsage
    cache_hits: int
    request_count: int


class EmbeddingProviderError(RuntimeError):
    def __init__(
        self,
        category: str,
        attempt: EmbeddingFailureAttempt | None = None,
    ) -> None:
        self.category = category
        self.attempt = attempt
        super().__init__(f"embedding provider failure: {category}")


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    provider: str
    model: str
    usage: EmbeddingUsage
    cache_hits: int
    request_count: int


class EmbeddingClient(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    def embed(self, texts: list[str]) -> EmbeddingResult: ...


class OpenAIEmbeddingClient:
    """Embeds batches through an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._http_client = http_client or httpx.Client(
            timeout=settings.embedding_timeout_seconds
        )
        self._cache: dict[tuple[str, str, str], list[float]] = {}

    @property
    def provider(self) -> str:
        parsed = urlparse(self._settings.embedding_base_url)
        return parsed.hostname or parsed.netloc or self._settings.embedding_base_url

    @property
    def model(self) -> str:
        return self._settings.embedding_model

    def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            raise ValueError("texts must not be empty")

        api_key = self._settings.embedding_api_key
        api_key_value = api_key.get_secret_value() if api_key is not None else ""
        if not api_key_value.strip():
            raise MissingEmbeddingCredentialError(
                "EMBEDDING_API_KEY is required for embedding requests"
            )

        keys = [self._cache_key(text) for text in texts]
        cache_hits = sum(key in self._cache for key in keys)
        uncached_texts = self._unique_uncached_texts(texts, keys)
        usage = EmbeddingUsage(prompt_tokens=None, total_tokens=None)
        attempt = EmbeddingFailureAttempt(
            provider=self.provider,
            model=self.model,
            usage=usage,
            cache_hits=cache_hits,
            request_count=int(bool(uncached_texts)),
        )

        if uncached_texts:
            vectors, usage = self._request_embeddings(
                uncached_texts,
                api_key_value,
                attempt,
            )
            attempt = replace(attempt, usage=usage)
            self._validate_dimensions(
                [
                    *(self._cache[key] for key in keys if key in self._cache),
                    *vectors,
                ],
                attempt=attempt,
            )
            for text, vector in zip(uncached_texts, vectors, strict=True):
                self._cache[self._cache_key(text)] = vector

        vectors = [self._cache[key] for key in keys]
        self._validate_dimensions(vectors, attempt=attempt)
        return EmbeddingResult(
            vectors=[vector.copy() for vector in vectors],
            provider=self.provider,
            model=self.model,
            usage=usage,
            cache_hits=cache_hits,
            request_count=int(bool(uncached_texts)),
        )

    def _cache_key(self, text: str) -> tuple[str, str, str]:
        return (
            self._settings.embedding_base_url,
            self._settings.embedding_model,
            text,
        )

    def _unique_uncached_texts(
        self,
        texts: list[str],
        keys: list[tuple[str, str, str]],
    ) -> list[str]:
        seen: set[tuple[str, str, str]] = set()
        unique_texts: list[str] = []
        for text, key in zip(texts, keys, strict=True):
            if key not in self._cache and key not in seen:
                seen.add(key)
                unique_texts.append(text)
        return unique_texts

    def _request_embeddings(
        self,
        texts: list[str],
        api_key: str,
        attempt: EmbeddingFailureAttempt,
    ) -> tuple[list[list[float]], EmbeddingUsage]:
        transport_category: str | None = None
        try:
            response = self._http_client.post(
                f"{self._settings.embedding_base_url.rstrip('/')}/embeddings",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": self.model, "input": texts},
                timeout=self._settings.embedding_timeout_seconds,
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            transport_category = "timeout"
        except httpx.HTTPStatusError:
            transport_category = "http_error"
        except httpx.TransportError:
            transport_category = "http_error"
        except httpx.HTTPError:
            transport_category = "http_error"

        if transport_category is not None:
            raise EmbeddingProviderError(transport_category, attempt=attempt)

        invalid_json = False
        try:
            body = response.json()
        except (TypeError, ValueError):
            invalid_json = True

        if invalid_json:
            raise EmbeddingProviderError("invalid_response", attempt=attempt)

        usage = self._usage_from_response(body)
        attempt = replace(attempt, usage=usage)
        vector_error_category: str | None = None
        try:
            vectors = self._vectors_from_response(body, len(texts))
        except EmbeddingProviderError as error:
            vector_error_category = error.category
        except OverflowError:
            vector_error_category = "invalid_response"

        if vector_error_category is not None:
            raise EmbeddingProviderError(vector_error_category, attempt=attempt)
        return vectors, usage

    @staticmethod
    def _vectors_from_response(body: Any, expected_count: int) -> list[list[float]]:
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise EmbeddingProviderError("invalid_response")

        by_index: dict[int, list[float]] = {}
        for item in body["data"]:
            if not isinstance(item, dict):
                raise EmbeddingProviderError("invalid_response")
            index = item.get("index")
            vector = item.get("embedding")
            if type(index) is not int or index in by_index:
                raise EmbeddingProviderError("invalid_response")
            by_index[index] = OpenAIEmbeddingClient._validated_vector(vector)

        if set(by_index) != set(range(expected_count)):
            raise EmbeddingProviderError("invalid_response")

        vectors = [by_index[index] for index in range(expected_count)]
        OpenAIEmbeddingClient._validate_dimensions(vectors)
        return vectors

    @staticmethod
    def _validated_vector(value: Any) -> list[float]:
        if not isinstance(value, list) or not value:
            raise EmbeddingProviderError("invalid_response")

        vector: list[float] = []
        for component in value:
            if isinstance(component, bool) or not isinstance(component, (int, float)):
                raise EmbeddingProviderError("invalid_response")
            number = float(component)
            if not isfinite(number):
                raise EmbeddingProviderError("invalid_response")
            vector.append(number)
        return vector

    @staticmethod
    def _validate_dimensions(
        vectors: list[list[float]],
        attempt: EmbeddingFailureAttempt | None = None,
    ) -> None:
        if vectors and any(len(vector) != len(vectors[0]) for vector in vectors[1:]):
            raise EmbeddingProviderError("invalid_response", attempt=attempt)

    @staticmethod
    def _usage_from_response(body: Any) -> EmbeddingUsage:
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict):
            return EmbeddingUsage(prompt_tokens=None, total_tokens=None)
        return EmbeddingUsage(
            prompt_tokens=OpenAIEmbeddingClient._token_count(usage.get("prompt_tokens")),
            total_tokens=OpenAIEmbeddingClient._token_count(usage.get("total_tokens")),
        )

    @staticmethod
    def _token_count(value: Any) -> int | None:
        return value if type(value) is int and value >= 0 else None
