import json
from collections.abc import Callable

import httpx
import pytest

from academic_kg.config import Settings
from academic_kg.extraction.embeddings import (
    EmbeddingProviderError,
    MissingEmbeddingCredentialError,
    OpenAIEmbeddingClient,
)


def _exception_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    pending = [error]
    while pending:
        current = pending.pop()
        if any(current is item for item in chain):
            continue
        chain.append(current)
        pending.extend(
            item
            for item in (current.__cause__, current.__context__)
            if item is not None
        )
    return chain


def test_embedding_client_posts_chatanywhere_batch_and_preserves_input_order() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer embedding-secret"
        assert json.loads(request.content) == {
            "model": "text-embedding-3-small",
            "input": ["ontology extraction", "schema guided extraction"],
        }
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.9, 0.1]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="embedding-secret",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = client.embed(
        ["ontology extraction", "schema guided extraction"]
    )

    assert result.vectors == [[1.0, 0.0], [0.9, 0.1]]
    assert result.provider == "api.chatanywhere.tech"
    assert result.model == "text-embedding-3-small"
    assert result.usage.prompt_tokens == 7
    assert result.cache_hits == 0
    assert result.request_count == 1
    assert len(requests) == 1


def test_embedding_client_reuses_cache_and_expands_duplicate_inputs() -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            200,
            json={
                "model": "text-embedding-3-small",
                "data": [{"index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="embedding-secret",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    first = client.embed(["same text", "same text"])
    second = client.embed(["same text"])

    assert first.vectors == [[1.0, 0.0], [1.0, 0.0]]
    assert first.request_count == 1
    assert second.vectors == [[1.0, 0.0]]
    assert second.request_count == 0
    assert second.cache_hits == 1
    assert request_count == 1


def test_embedding_client_requires_key_before_http_request() -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(500)

    client = OpenAIEmbeddingClient(
        Settings(_env_file=None, embedding_enabled=False),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(
        MissingEmbeddingCredentialError,
        match="EMBEDDING_API_KEY",
    ):
        client.embed(["text"])

    assert request_count == 0


@pytest.mark.parametrize("embedding_api_key", ["", "   "])
def test_embedding_client_rejects_blank_key_before_http_request(
    embedding_api_key: str,
) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(500)

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=False,
            embedding_api_key=embedding_api_key,
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(MissingEmbeddingCredentialError, match="EMBEDDING_API_KEY"):
        client.embed(["text"])

    assert request_count == 0


def test_embedding_client_rejects_empty_input() -> None:
    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="embedding-secret",
        )
    )

    with pytest.raises(ValueError, match="texts must not be empty"):
        client.embed([])


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "embedding": [1.0, 0.0]}],
        [
            {"index": 0, "embedding": [1.0, 0.0]},
            {"index": 0, "embedding": [0.0, 1.0]},
        ],
        [
            {"index": 0, "embedding": []},
            {"index": 1, "embedding": [0.0, 1.0]},
        ],
        [
            {"index": 0, "embedding": [1.0, 0.0]},
            {"index": 1, "embedding": [0.0, 1.0, 0.0]},
        ],
        [
            {"index": 0, "embedding": ["not-a-number", 0.0]},
            {"index": 1, "embedding": [0.0, 1.0]},
        ],
        [
            {"index": 0, "embedding": [float("nan"), 0.0]},
            {"index": 1, "embedding": [0.0, 1.0]},
        ],
    ],
)
def test_embedding_client_rejects_invalid_vectors(
    data: list[dict[str, object]],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        first_embedding = data[0]["embedding"]
        if (
            isinstance(first_embedding, list)
            and first_embedding
            and first_embedding[0] != first_embedding[0]
        ):
            return httpx.Response(
                200,
                content=(
                    b'{"model":"text-embedding-3-small","data":['
                    b'{"index":0,"embedding":[NaN,0.0]},'
                    b'{"index":1,"embedding":[0.0,1.0]}]}'
                ),
                headers={"Content-Type": "application/json"},
            )
        return httpx.Response(
            200,
            json={"model": "text-embedding-3-small", "data": data},
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="embedding-secret",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["first", "second"])

    assert caught.value.category == "invalid_response"
    assert "embedding-secret" not in str(caught.value)
    assert _exception_chain(caught.value) == [caught.value]


def test_embedding_client_converts_huge_integer_to_safe_provider_error() -> None:
    api_key = "overflow-api-key-do-not-leak"
    response_secret = "overflow-response-body-do-not-leak"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [10**400, 0]}],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
                "debug": response_secret,
            },
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key=api_key,
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["overflow"])

    assert caught.value.category == "invalid_response"
    attempt = caught.value.attempt
    assert attempt is not None
    assert attempt.provider == "api.chatanywhere.tech"
    assert attempt.model == "text-embedding-3-small"
    assert attempt.cache_hits == 0
    assert attempt.request_count == 1
    assert attempt.usage.prompt_tokens == 3
    assert attempt.usage.total_tokens == 3
    serialized_error = repr(caught.value.__dict__)
    assert api_key not in str(caught.value)
    assert api_key not in serialized_error
    assert response_secret not in serialized_error
    assert _exception_chain(caught.value) == [caught.value]


def test_embedding_timeout_preserves_cache_hit_and_request_attempt() -> None:
    api_key = "timeout-api-key-do-not-leak"
    exception_secret = "timeout-message-do-not-leak"
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
            )
        raise httpx.ReadTimeout(exception_secret, request=request)

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key=api_key,
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.embed(["cached"])

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["cached", "fresh"])

    assert caught.value.category == "timeout"
    attempt = caught.value.attempt
    assert attempt is not None
    assert attempt.cache_hits == 1
    assert attempt.request_count == 1
    assert attempt.usage.prompt_tokens is None
    assert attempt.usage.total_tokens is None
    serialized_error = repr(caught.value.__dict__)
    assert api_key not in str(caught.value)
    assert api_key not in serialized_error
    assert exception_secret not in serialized_error
    assert _exception_chain(caught.value) == [caught.value]


def test_invalid_vector_preserves_valid_provider_usage() -> None:
    response_secret = "invalid-vector-response-do-not-leak"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": ["invalid", 0.0]}],
                "usage": {"prompt_tokens": 11, "total_tokens": 13},
                "debug": response_secret,
            },
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="invalid-vector-api-key-do-not-leak",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["invalid"])

    assert caught.value.category == "invalid_response"
    attempt = caught.value.attempt
    assert attempt is not None
    assert attempt.usage.prompt_tokens == 11
    assert attempt.usage.total_tokens == 13
    assert "invalid-vector-api-key-do-not-leak" not in str(caught.value)
    assert response_secret not in repr(caught.value.__dict__)
    assert _exception_chain(caught.value) == [caught.value]


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {
            "prompt_tokens": "invalid-usage-response-do-not-leak",
            "total_tokens": -1,
        },
    ],
)
def test_invalid_usage_is_ignored_during_invalid_vector_failure(
    usage: object,
) -> None:
    response_secret = "invalid-usage-response-do-not-leak"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": []}],
                "usage": usage,
                "debug": response_secret,
            },
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="invalid-usage-api-key-do-not-leak",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["invalid"])

    assert caught.value.category == "invalid_response"
    attempt = caught.value.attempt
    assert attempt is not None
    assert attempt.usage.prompt_tokens is None
    assert attempt.usage.total_tokens is None
    assert "invalid-usage-api-key-do-not-leak" not in str(caught.value)
    assert response_secret not in repr(caught.value.__dict__)
    assert _exception_chain(caught.value) == [caught.value]


@pytest.mark.parametrize(
    ("handler", "expected_category"),
    [
        (
            lambda request: (_ for _ in ()).throw(
                httpx.ReadTimeout("timed out", request=request)
            ),
            "timeout",
        ),
        (
            lambda request: httpx.Response(
                503,
                text="http-status-body-do-not-leak",
            ),
            "http_error",
        ),
        (
            lambda request: (_ for _ in ()).throw(
                httpx.ConnectError(
                    "transport-message-do-not-leak",
                    request=request,
                )
            ),
            "http_error",
        ),
    ],
)
def test_embedding_client_reports_safe_transport_category(
    handler: Callable[[httpx.Request], httpx.Response],
    expected_category: str,
) -> None:
    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="embedding-secret",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["text"])

    assert caught.value.category == expected_category
    attempt = caught.value.attempt
    assert attempt is not None
    assert attempt.cache_hits == 0
    assert attempt.request_count == 1
    assert "embedding-secret" not in str(caught.value)
    assert "http-status-body-do-not-leak" not in repr(caught.value.__dict__)
    assert "transport-message-do-not-leak" not in repr(caught.value.__dict__)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert _exception_chain(caught.value) == [caught.value]


def test_embedding_client_does_not_cache_vector_with_wrong_dimension() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        requested_text = json.loads(request.content)["input"][0]
        if requested_text == "cached":
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
            )
        if len(requests) == 2:
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]},
            )
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.0, 1.0]}]},
        )

    client = OpenAIEmbeddingClient(
        Settings(
            _env_file=None,
            embedding_enabled=True,
            embedding_api_key="embedding-secret",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert client.embed(["cached"]).vectors == [[1.0, 0.0]]

    with pytest.raises(EmbeddingProviderError) as caught:
        client.embed(["cached", "fresh"])

    assert caught.value.category == "invalid_response"
    assert client.embed(["fresh"]).vectors == [[0.0, 1.0]]
    assert len(requests) == 3
