import re
import unicodedata
from dataclasses import dataclass
from math import isfinite, sqrt

from pydantic import JsonValue

from rapidfuzz import fuzz

from academic_kg.extraction.embeddings import (
    EmbeddingClient,
    EmbeddingFailureAttempt,
    EmbeddingProviderError,
    EmbeddingResult,
)
from academic_kg.models import EntityType


NORMALIZATION_VERSION = "1.0.0"
FUZZY_MATCH_THRESHOLD = 95.0

ALIASES = {
    EntityType.METRIC: {
        "f-1": "f1",
        "f1 score": "f1",
        "mrr": "mean reciprocal rank",
    },
    EntityType.DATASET: {
        "scierc dataset": "scierc",
        "fb15k 237": "fb15k-237",
    },
}

_TYPE_SUFFIXES = {
    EntityType.DATASET: (" dataset",),
    EntityType.METRIC: (" score", " metric"),
}
_TRAILING_PARENTHETICAL_RE = re.compile(
    r"^(?P<label>.+?)\s*\((?P<short>[A-Za-z0-9-]{2,12})\)\s*$"
)
_WHITESPACE_RE = re.compile(r"\s+")
_DASHES = frozenset("‐‑‒–—―−")
_PRESERVED_PUNCTUATION = frozenset("-@+")
_WARNING_CATEGORIES = frozenset(
    {"timeout", "http_error", "invalid_response", "invalid_vector"}
)


@dataclass(frozen=True)
class NormalizationTraceSnapshot:
    semantic_matches: int
    cache_hits: int
    request_count: int
    prompt_tokens: int
    total_tokens: int
    warning_count: int
    embedding_calls: int


def _is_acronym(label: str, short: str) -> bool:
    words = re.findall(r"[A-Za-z0-9]+", label)
    initials = "".join(word[0] for word in words)
    compact_label = "".join(words)
    compact_short = re.sub(r"[^A-Za-z0-9]", "", short)
    return compact_short.casefold() in {
        initials.casefold(),
        compact_label.casefold(),
    }


def _cleanup_punctuation(value: str) -> str:
    cleaned: list[str] = []
    for character in value:
        if character in _DASHES:
            cleaned.append("-")
        elif (
            character.isalnum()
            or character.isspace()
            or character in _PRESERVED_PUNCTUATION
        ):
            cleaned.append(character)
        else:
            cleaned.append(" ")
    return _WHITESPACE_RE.sub(" ", "".join(cleaned)).strip()


def _normalized_value(entity_type: EntityType, mention: str) -> str:
    value = unicodedata.normalize("NFKC", mention).strip()
    parenthetical = _TRAILING_PARENTHETICAL_RE.fullmatch(value)
    if parenthetical and _is_acronym(
        parenthetical.group("label"),
        parenthetical.group("short"),
    ):
        value = parenthetical.group("label")

    value = _cleanup_punctuation(value.casefold())
    aliases = ALIASES.get(entity_type, {})
    value = aliases.get(value, value)
    for suffix in _TYPE_SUFFIXES.get(entity_type, ()):
        if value.endswith(suffix) and len(value) > len(suffix):
            value = value[: -len(suffix)].rstrip()
            break
    return aliases.get(value, value)


class EntityNormalizer:
    """Create deterministic canonical names and reuse close accepted names."""

    def __init__(
        self,
        embedding_client: EmbeddingClient | None = None,
        embedding_similarity_threshold: float = 0.86,
    ) -> None:
        if not 0 <= embedding_similarity_threshold <= 1:
            raise ValueError("embedding_similarity_threshold must be between 0 and 1")
        self._accepted: dict[EntityType, set[str]] = {
            entity_type: set() for entity_type in EntityType
        }
        self._embedding_client = embedding_client
        self._embedding_similarity_threshold = embedding_similarity_threshold
        self._semantic_matches = 0
        self._cache_hits = 0
        self._request_count = 0
        self._prompt_tokens = 0
        self._total_tokens = 0
        self._warnings: list[dict[str, str | None]] = []
        self._embedding_calls = 0

    def canonicalize(
        self,
        entity_type: EntityType,
        mention: str,
        entity_id: str | None = None,
    ) -> str:
        if not isinstance(entity_type, EntityType):
            raise TypeError("entity_type must be an EntityType")

        normalized = _normalized_value(entity_type, mention)
        if not normalized:
            raise ValueError("mention has no canonical content")

        accepted = self._accepted[entity_type]
        best_match: str | None = None
        best_score = -1.0
        for candidate in sorted(accepted):
            score = fuzz.ratio(normalized, candidate)
            if score > best_score:
                best_match = candidate
                best_score = score

        if best_match is not None and best_score >= FUZZY_MATCH_THRESHOLD:
            accepted.add(best_match)
            return best_match

        if not accepted or self._embedding_client is None:
            accepted.add(normalized)
            return normalized

        canonical = self._semantic_canonical(
            normalized,
            sorted(accepted),
            entity_id,
        )
        accepted.add(canonical)
        return canonical

    def trace_snapshot(self) -> NormalizationTraceSnapshot:
        return NormalizationTraceSnapshot(
            semantic_matches=self._semantic_matches,
            cache_hits=self._cache_hits,
            request_count=self._request_count,
            prompt_tokens=self._prompt_tokens,
            total_tokens=self._total_tokens,
            warning_count=len(self._warnings),
            embedding_calls=self._embedding_calls,
        )

    def trace_since(self, snapshot: NormalizationTraceSnapshot) -> dict[str, JsonValue]:
        warnings = self._warnings[snapshot.warning_count :]
        embedding_calls = self._embedding_calls - snapshot.embedding_calls
        if self._embedding_client is None:
            status = "disabled"
        elif warnings:
            status = "fallback"
        elif embedding_calls:
            status = "used"
        else:
            status = "not_needed"
        return {
            "status": status,
            "provider": (
                self._embedding_client.provider if self._embedding_client is not None else None
            ),
            "model": (
                self._embedding_client.model if self._embedding_client is not None else None
            ),
            "similarity_threshold": self._embedding_similarity_threshold,
            "semantic_matches": self._semantic_matches - snapshot.semantic_matches,
            "cache_hits": self._cache_hits - snapshot.cache_hits,
            "request_count": self._request_count - snapshot.request_count,
            "prompt_tokens": self._prompt_tokens - snapshot.prompt_tokens,
            "total_tokens": self._total_tokens - snapshot.total_tokens,
            "warnings": warnings,
        }

    def _semantic_canonical(
        self,
        normalized: str,
        candidates: list[str],
        entity_id: str | None,
    ) -> str:
        try:
            result = self._embedding_client.embed([normalized, *candidates])
        except EmbeddingProviderError as error:
            if error.attempt is not None:
                self._record_embedding_attempt(error.attempt)
            self._record_warning(entity_id, self._warning_category(error))
            return normalized

        self._record_embedding_result(result)
        if len(result.vectors) != len(candidates) + 1:
            self._record_warning(entity_id, "invalid_vector")
            return normalized

        query = result.vectors[0]
        best_match: str | None = None
        best_similarity = -1.0
        for candidate, vector in zip(candidates, result.vectors[1:], strict=True):
            similarity = _cosine_similarity(query, vector)
            if similarity is None:
                self._record_warning(entity_id, "invalid_vector")
                return normalized
            if similarity > best_similarity:
                best_match = candidate
                best_similarity = similarity

        if (
            best_match is not None
            and best_similarity >= self._embedding_similarity_threshold
        ):
            self._semantic_matches += 1
            return best_match
        return normalized

    def _record_embedding_result(self, result: EmbeddingResult) -> None:
        self._embedding_calls += 1
        self._cache_hits += result.cache_hits
        self._request_count += result.request_count
        self._prompt_tokens += result.usage.prompt_tokens or 0
        self._total_tokens += result.usage.total_tokens or 0

    def _record_embedding_attempt(self, attempt: EmbeddingFailureAttempt) -> None:
        self._embedding_calls += 1
        self._cache_hits += attempt.cache_hits
        self._request_count += attempt.request_count
        self._prompt_tokens += attempt.usage.prompt_tokens or 0
        self._total_tokens += attempt.usage.total_tokens or 0

    def _record_warning(self, entity_id: str | None, category: str) -> None:
        self._warnings.append({"entity_id": entity_id, "category": category})

    @staticmethod
    def _warning_category(error: EmbeddingProviderError) -> str:
        return error.category if error.category in _WARNING_CATEGORIES else "invalid_response"


def _cosine_similarity(left: list[float], right: list[float]) -> float | None:
    if not left or len(left) != len(right):
        return None

    dot_product = 0.0
    left_norm_squared = 0.0
    right_norm_squared = 0.0
    for left_component, right_component in zip(left, right, strict=True):
        if (
            isinstance(left_component, bool)
            or isinstance(right_component, bool)
            or not isinstance(left_component, (int, float))
            or not isinstance(right_component, (int, float))
        ):
            return None
        try:
            left_number = float(left_component)
            right_number = float(right_component)
        except OverflowError:
            return None
        if not isfinite(left_number) or not isfinite(right_number):
            return None
        dot_product += left_number * right_number
        left_norm_squared += left_number * left_number
        right_norm_squared += right_number * right_number
        if not all(
            isfinite(value)
            for value in (dot_product, left_norm_squared, right_norm_squared)
        ):
            return None

    denominator = sqrt(left_norm_squared) * sqrt(right_norm_squared)
    if not isfinite(denominator) or denominator == 0:
        return None
    similarity = dot_product / denominator
    return similarity if isfinite(similarity) else None
