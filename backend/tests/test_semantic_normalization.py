import json

import pytest

from academic_kg.extraction.embeddings import (
    EmbeddingFailureAttempt,
    EmbeddingProviderError,
    EmbeddingResult,
    EmbeddingUsage,
)
from academic_kg.extraction.normalizer import EntityNormalizer
from academic_kg.models import EntityType


class FakeEmbeddingClient:
    provider = "fake.provider"
    model = "fake-embedding"

    def __init__(
        self,
        vectors: dict[str, list[float]],
        error: EmbeddingProviderError | None = None,
    ) -> None:
        self.vectors = vectors
        self.error = error
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> EmbeddingResult:
        self.calls.append(texts)
        if self.error is not None:
            raise self.error
        return EmbeddingResult(
            vectors=[self.vectors[text] for text in texts],
            provider=self.provider,
            model=self.model,
            usage=EmbeddingUsage(prompt_tokens=3, total_tokens=3),
            cache_hits=0,
            request_count=1,
        )


class FixedEmbeddingClient:
    provider = "fake.provider"
    model = "fake-embedding"

    def __init__(self, vectors: list[list[object]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(
            vectors=self.vectors,  # type: ignore[arg-type]
            provider=self.provider,
            model=self.model,
            usage=EmbeddingUsage(prompt_tokens=3, total_tokens=3),
            cache_hits=0,
            request_count=1,
        )


class ScriptedEmbeddingClient:
    provider = "fake.provider"
    model = "fake-embedding"

    def __init__(
        self,
        responses: list[EmbeddingResult | EmbeddingProviderError],
    ) -> None:
        self.responses = responses
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> EmbeddingResult:
        self.calls.append(texts)
        response = self.responses.pop(0)
        if isinstance(response, EmbeddingProviderError):
            raise response
        return response


def _embedding_result(
    vectors: list[list[float]],
    *,
    cache_hits: int,
    request_count: int,
    prompt_tokens: int,
    total_tokens: int,
) -> EmbeddingResult:
    return EmbeddingResult(
        vectors=vectors,
        provider="fake.provider",
        model="fake-embedding",
        usage=EmbeddingUsage(
            prompt_tokens=prompt_tokens,
            total_tokens=total_tokens,
        ),
        cache_hits=cache_hits,
        request_count=request_count,
    )


def test_semantic_match_reuses_same_type_canonical_name_above_threshold() -> None:
    client = FakeEmbeddingClient(
        {
            "ontology-guided extraction": [1.0, 0.0],
            "schema-constrained relation mining": [0.99, 0.01],
        }
    )
    normalizer = EntityNormalizer(
        embedding_client=client,
        embedding_similarity_threshold=0.95,
    )

    first = normalizer.canonicalize(
        EntityType.METHOD,
        "Ontology-guided extraction",
        entity_id="method-1",
    )
    second = normalizer.canonicalize(
        EntityType.METHOD,
        "Schema-constrained relation mining",
        entity_id="method-2",
    )

    assert first == "ontology-guided extraction"
    assert second == first


def test_semantic_match_below_threshold_keeps_new_name() -> None:
    client = FakeEmbeddingClient(
        {
            "first method": [1.0, 0.0],
            "second method": [0.0, 1.0],
        }
    )
    normalizer = EntityNormalizer(client, 0.95)

    assert normalizer.canonicalize(EntityType.METHOD, "First method") == "first method"
    assert normalizer.canonicalize(EntityType.METHOD, "Second method") == "second method"


def test_semantic_matching_never_crosses_entity_types() -> None:
    client = FakeEmbeddingClient(
        {
            "shared method": [1.0, 0.0],
            "shared corpus": [1.0, 0.0],
        }
    )
    normalizer = EntityNormalizer(client, 0.95)

    method = normalizer.canonicalize(EntityType.METHOD, "Shared method")
    dataset = normalizer.canonicalize(EntityType.DATASET, "Shared corpus")

    assert method == "shared method"
    assert dataset == "shared corpus"
    assert client.calls == []


def test_fuzzy_match_short_circuits_embedding() -> None:
    client = FakeEmbeddingClient({})
    normalizer = EntityNormalizer(client, 0.95)
    normalizer.canonicalize(EntityType.METHOD, "ontology guided extraction")

    canonical = normalizer.canonicalize(
        EntityType.METHOD,
        "ontology guided extractions",
    )

    assert canonical == "ontology guided extraction"
    assert client.calls == []


def test_semantic_tie_uses_ascending_canonical_name() -> None:
    client = FakeEmbeddingClient(
        {
            "alpha method": [1.0, 0.0],
            "beta method": [0.0, 1.0],
            "candidate method": [1.0, 1.0],
        }
    )
    normalizer = EntityNormalizer(client, 0.70)
    normalizer.canonicalize(EntityType.METHOD, "Beta method")
    normalizer.canonicalize(EntityType.METHOD, "Alpha method")

    assert (
        normalizer.canonicalize(EntityType.METHOD, "Candidate method")
        == "alpha method"
    )


def test_zero_vector_falls_back_without_leaking_details() -> None:
    client = FakeEmbeddingClient(
        {
            "first method": [1.0, 0.0],
            "zero method": [0.0, 0.0],
        }
    )
    normalizer = EntityNormalizer(client, 0.95)
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    canonical = normalizer.canonicalize(
        EntityType.METHOD,
        "Zero method",
        entity_id="method-zero",
    )
    trace = normalizer.trace_since(snapshot)

    assert canonical == "zero method"
    assert trace["status"] == "fallback"
    assert trace["warnings"] == [
        {"entity_id": "method-zero", "category": "invalid_vector"}
    ]


def test_trace_since_reports_only_work_after_snapshot() -> None:
    normalizer = EntityNormalizer(
        embedding_client=FakeEmbeddingClient(
            {
                "ontology-guided extraction": [1.0, 0.0],
                "schema-constrained relation mining": [0.99, 0.01],
            }
        ),
        embedding_similarity_threshold=0.95,
    )
    snapshot = normalizer.trace_snapshot()

    normalizer.canonicalize(
        EntityType.METHOD,
        "Ontology-guided extraction",
        entity_id="method-1",
    )
    normalizer.canonicalize(
        EntityType.METHOD,
        "Schema-constrained relation mining",
        entity_id="method-2",
    )

    trace = normalizer.trace_since(snapshot)
    assert trace["status"] == "used"
    assert trace["semantic_matches"] == 1
    assert trace["request_count"] == 1
    assert trace["model"] == "fake-embedding"
    assert trace["similarity_threshold"] == 0.95
    assert trace["warnings"] == []


def test_embedding_error_falls_back_without_leaking_details() -> None:
    secret = "https://secret.example.invalid?token=do-not-leak"
    error = EmbeddingProviderError(
        "timeout",
        attempt=EmbeddingFailureAttempt(
            provider="fake.provider",
            model="fake-embedding",
            usage=EmbeddingUsage(prompt_tokens=None, total_tokens=None),
            cache_hits=1,
            request_count=1,
        ),
    )
    error.args = (secret,)
    normalizer = EntityNormalizer(
        embedding_client=FakeEmbeddingClient(
            {"first method": [1.0, 0.0]},
            error=error,
        ),
        embedding_similarity_threshold=0.95,
    )
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    assert (
        normalizer.canonicalize(
            EntityType.METHOD,
            "Second method",
            entity_id="method-timeout",
        )
        == "second method"
    )

    trace = normalizer.trace_since(snapshot)
    assert trace["status"] == "fallback"
    assert trace["warnings"] == [
        {"entity_id": "method-timeout", "category": "timeout"}
    ]
    assert trace["cache_hits"] == 1
    assert trace["request_count"] == 1
    assert secret not in json.dumps(trace)


def test_invalid_response_failure_preserves_valid_usage_counters() -> None:
    normalizer = EntityNormalizer(
        embedding_client=FakeEmbeddingClient(
            {"first method": [1.0, 0.0]},
            error=EmbeddingProviderError(
                "invalid_response",
                attempt=EmbeddingFailureAttempt(
                    provider="fake.provider",
                    model="fake-embedding",
                    usage=EmbeddingUsage(prompt_tokens=11, total_tokens=13),
                    cache_hits=0,
                    request_count=1,
                ),
            ),
        ),
        embedding_similarity_threshold=0.95,
    )
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    assert (
        normalizer.canonicalize(
            EntityType.METHOD,
            "Invalid response method",
            entity_id="method-invalid-response",
        )
        == "invalid response method"
    )

    trace = normalizer.trace_since(snapshot)
    assert trace["status"] == "fallback"
    assert trace["request_count"] == 1
    assert trace["prompt_tokens"] == 11
    assert trace["total_tokens"] == 13
    assert trace["warnings"] == [
        {"entity_id": "method-invalid-response", "category": "invalid_response"}
    ]


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_embedding_similarity_threshold_requires_unit_interval(threshold: float) -> None:
    with pytest.raises(
        ValueError,
        match="embedding_similarity_threshold must be between 0 and 1",
    ):
        EntityNormalizer(embedding_similarity_threshold=threshold)


def test_mismatched_embedding_dimensions_fall_back_with_safe_warning() -> None:
    normalizer = EntityNormalizer(
        FixedEmbeddingClient([[1.0, 0.0]]),
        embedding_similarity_threshold=0.95,
    )
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    assert (
        normalizer.canonicalize(
            EntityType.METHOD,
            "Second method",
            entity_id="method-dimension",
        )
        == "second method"
    )
    assert normalizer.trace_since(snapshot)["warnings"] == [
        {"entity_id": "method-dimension", "category": "invalid_vector"}
    ]


def test_unequal_embedding_component_dimensions_fall_back_safely() -> None:
    normalizer = EntityNormalizer(
        FixedEmbeddingClient([[1.0, 0.0], [1.0, 0.0, 0.0]]),
        embedding_similarity_threshold=0.95,
    )
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    assert (
        normalizer.canonicalize(
            EntityType.METHOD,
            "Second method",
            entity_id="method-component-dimension",
        )
        == "second method"
    )
    trace = normalizer.trace_since(snapshot)
    assert trace["status"] == "fallback"
    assert trace["warnings"] == [
        {"entity_id": "method-component-dimension", "category": "invalid_vector"}
    ]


@pytest.mark.parametrize(
    ("vectors", "entity_id"),
    [
        ([[float("nan"), 0.0], [1.0, 0.0]], "method-non-finite"),
        ([["not-a-number", 0.0], [1.0, 0.0]], "method-non-numeric"),
    ],
)
def test_invalid_embedding_components_fall_back_with_safe_warning(
    vectors: list[list[object]],
    entity_id: str,
) -> None:
    normalizer = EntityNormalizer(
        FixedEmbeddingClient(vectors),
        embedding_similarity_threshold=0.95,
    )
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    assert (
        normalizer.canonicalize(
            EntityType.METHOD,
            "Second method",
            entity_id=entity_id,
        )
        == "second method"
    )
    trace = normalizer.trace_since(snapshot)
    assert trace["status"] == "fallback"
    assert trace["warnings"] == [
        {"entity_id": entity_id, "category": "invalid_vector"}
    ]


def test_extreme_integer_embedding_component_falls_back_with_safe_warning() -> None:
    normalizer = EntityNormalizer(
        FixedEmbeddingClient([[10**400, 0], [1.0, 0.0]]),
        embedding_similarity_threshold=0.95,
    )
    normalizer.canonicalize(EntityType.METHOD, "First method")
    snapshot = normalizer.trace_snapshot()

    assert (
        normalizer.canonicalize(
            EntityType.METHOD,
            "Second method",
            entity_id="method-overflow",
        )
        == "second method"
    )
    trace = normalizer.trace_since(snapshot)
    assert trace["status"] == "fallback"
    assert trace["warnings"] == [
        {"entity_id": "method-overflow", "category": "invalid_vector"}
    ]


def test_trace_status_precedence() -> None:
    disabled = EntityNormalizer()
    disabled_snapshot = disabled.trace_snapshot()

    not_needed = EntityNormalizer(FakeEmbeddingClient({}))
    not_needed_snapshot = not_needed.trace_snapshot()
    not_needed.canonicalize(EntityType.METHOD, "First method")

    used = EntityNormalizer(
        FakeEmbeddingClient(
            {
                "first method": [1.0, 0.0],
                "second method": [1.0, 0.0],
            }
        )
    )
    used.canonicalize(EntityType.METHOD, "First method")
    used_snapshot = used.trace_snapshot()
    used.canonicalize(EntityType.METHOD, "Second method")

    fallback = EntityNormalizer(
        FixedEmbeddingClient([[0.0, 0.0], [1.0, 0.0]])
    )
    fallback.canonicalize(EntityType.METHOD, "First method")
    fallback_snapshot = fallback.trace_snapshot()
    fallback.canonicalize(EntityType.METHOD, "Second method")

    assert (
        disabled.trace_since(disabled_snapshot)["status"],
        not_needed.trace_since(not_needed_snapshot)["status"],
        used.trace_since(used_snapshot)["status"],
        fallback.trace_since(fallback_snapshot)["status"],
    ) == ("disabled", "not_needed", "used", "fallback")


def test_trace_since_reports_only_post_snapshot_counters_and_warnings() -> None:
    client = ScriptedEmbeddingClient(
        [
            _embedding_result(
                [[1.0, 0.0], [1.0, 0.0]],
                cache_hits=1,
                request_count=2,
                prompt_tokens=5,
                total_tokens=7,
            ),
            EmbeddingProviderError("timeout"),
            _embedding_result(
                [[1.0, 0.0]] * 3,
                cache_hits=2,
                request_count=3,
                prompt_tokens=11,
                total_tokens=13,
            ),
            _embedding_result(
                [[0.0, 0.0], *([[1.0, 0.0]] * 2)],
                cache_hits=4,
                request_count=5,
                prompt_tokens=17,
                total_tokens=19,
            ),
        ]
    )
    normalizer = EntityNormalizer(client, embedding_similarity_threshold=0.95)
    normalizer.canonicalize(EntityType.METHOD, "First method")
    normalizer.canonicalize(
        EntityType.METHOD,
        "Second method",
        entity_id="before-match",
    )
    normalizer.canonicalize(
        EntityType.METHOD,
        "Before fallback",
        entity_id="before-warning",
    )
    snapshot = normalizer.trace_snapshot()

    normalizer.canonicalize(
        EntityType.METHOD,
        "After match",
        entity_id="after-match",
    )
    normalizer.canonicalize(
        EntityType.METHOD,
        "After fallback",
        entity_id="after-warning",
    )

    assert normalizer.trace_since(snapshot) == {
        "status": "fallback",
        "provider": "fake.provider",
        "model": "fake-embedding",
        "similarity_threshold": 0.95,
        "semantic_matches": 1,
        "cache_hits": 6,
        "request_count": 8,
        "prompt_tokens": 28,
        "total_tokens": 32,
        "warnings": [
            {"entity_id": "after-warning", "category": "invalid_vector"}
        ],
    }
