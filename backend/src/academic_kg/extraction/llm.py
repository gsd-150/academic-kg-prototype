import json
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import ValidationError

from academic_kg.config import Settings
from academic_kg.extraction.prompts import (
    ONTOLOGY_PROMPT_VERSION,
    UNCONSTRAINED_PROMPT_VERSION,
    ontology_prompt,
    unconstrained_prompt,
)
from academic_kg.models import (
    ExtractionMode,
    PreparedPaper,
    RawEntityCandidate,
    RawExtraction,
    RawFindingCandidate,
    StrictModel,
)


class MissingCredentialError(RuntimeError):
    """Raised when a real LLM mode is invoked without its required credential."""


class MalformedProviderResponseError(RuntimeError):
    """Raised when a chat provider returns an invalid response envelope."""

    def __init__(self) -> None:
        super().__init__("model provider returned an invalid response")


UNCONSTRAINED_BASELINE_CONFIDENCE = 0.5
UNCONSTRAINED_BASELINE_CONFIDENCE_POLICY = "fixed_unconstrained_baseline_0.5"


@dataclass(frozen=True)
class CompletionUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    prompt_cache_hit_tokens: int | None = None
    prompt_cache_miss_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class CompletionResult:
    content: str
    model: str
    usage: CompletionUsage
    finish_reason: str | None = None


def _usage_count(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class MalformedLLMFailureTrace:
    """Protected raw responses from the initial and repair attempts."""

    attempts: tuple[CompletionResult, CompletionResult]


class MalformedLLMResponseError(RuntimeError):
    """Safe public error carrying a protected two-attempt failure trace."""

    def __init__(self, trace: MalformedLLMFailureTrace) -> None:
        self.trace = trace
        super().__init__(
            "model output remained invalid after one repair attempt"
        )


class ChatCompletionClient:
    """Small OpenAI-compatible Chat Completions adapter with injected transport."""

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._http_client = http_client or httpx.Client(timeout=settings.llm_timeout_seconds)

    def complete(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        *,
        max_output_tokens: int | None = None,
        temperature: float = 0,
        thinking_mode: Literal["enabled", "disabled"] | None = None,
    ) -> CompletionResult:
        api_key = self._settings.llm_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise MissingCredentialError("LLM_API_KEY is required for real LLM modes")

        response_format: dict[str, Any] = {"type": "json_object"}
        if self._settings.llm_response_format == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "research_extraction",
                    "strict": True,
                    "schema": response_schema,
                },
            }

        response = self._http_client.post(
            f"{self._settings.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
            json={
                "model": self._settings.llm_model,
                "temperature": temperature,
                **({"max_tokens": max_output_tokens} if max_output_tokens is not None else {}),
                **({"thinking": {"type": thinking_mode}} if thinking_mode is not None else {}),
                "messages": messages,
                "response_format": response_format,
            },
            timeout=self._settings.llm_timeout_seconds,
        )
        response.raise_for_status()
        invalid_response = False
        content: str | None = None
        model: str | None = None
        usage: dict[str, Any] = {}
        finish_reason = None
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise TypeError
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                raise TypeError
            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                raise TypeError
            message = first_choice.get("message")
            if not isinstance(message, dict):
                raise TypeError
            content = message.get("content")
            reason_value = first_choice.get("finish_reason")
            if isinstance(reason_value, str):
                finish_reason = reason_value
            # A completed envelope can explicitly carry null instead of text.
            # Retain usage and let the output parser classify it as empty.
            if content is None and "content" in message and finish_reason is not None:
                content = ""
            model = body.get("model")
            if not isinstance(content, str) or not isinstance(model, str):
                raise TypeError
            usage_value = body.get("usage", {})
            usage = usage_value if isinstance(usage_value, dict) else {}
        except (IndexError, KeyError, TypeError, ValueError):
            invalid_response = True
        if invalid_response or content is None or model is None:
            raise MalformedProviderResponseError()
        completion_details = usage.get("completion_tokens_details")
        return CompletionResult(
            content=content,
            model=model,
            finish_reason=finish_reason,
            usage=CompletionUsage(
                prompt_tokens=_usage_count(usage, "prompt_tokens"),
                completion_tokens=_usage_count(usage, "completion_tokens"),
                prompt_cache_hit_tokens=_usage_count(usage, "prompt_cache_hit_tokens"),
                prompt_cache_miss_tokens=_usage_count(usage, "prompt_cache_miss_tokens"),
                reasoning_tokens=_usage_count(completion_details, "reasoning_tokens")
                if isinstance(completion_details, dict) else None,
            ),
        )


class _OntologyResponse(StrictModel):
    entities: list[RawEntityCandidate] = []
    findings: list[RawFindingCandidate] = []


class _Triple(StrictModel):
    subject: str
    predicate: str
    object: str


class _UnconstrainedResponse(StrictModel):
    triples: list[_Triple] = []


def _attempt_metadata(result: CompletionResult) -> dict[str, str | int | None]:
    return {
        "model": result.model,
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "raw_response": result.content,
    }


def _repair_messages(
    original: list[dict[str, str]],
    invalid_content: str,
) -> list[dict[str, str]]:
    """Retry with the source text and schema still in context.

    A repair prompt carrying only the malformed text cannot recover from a
    truncated response: the model no longer knows which abstract it was
    reading or which fields it must produce. Replaying the original turns
    keeps both available to the repair attempt.
    """
    return [
        *original,
        {"role": "assistant", "content": invalid_content},
        {
            "role": "user",
            "content": (
                "That response was not valid JSON for the required schema. "
                "Return the corrected JSON object only, with no other text."
            ),
        },
    ]


def _normalised_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).casefold().strip()


def _matching_sentence(subject: str, object_: str, paper: PreparedPaper) -> str | None:
    normalised_subject = _normalised_text(subject)
    normalised_object = _normalised_text(object_)
    for sentence in paper.sentences:
        normalised_sentence = _normalised_text(sentence.sentence_text)
        if normalised_subject in normalised_sentence and normalised_object in normalised_sentence:
            return sentence.sentence_text
    return None


class _BaseLLMExtractor:
    mode: ExtractionMode
    prompt_version: str

    def __init__(self, client: ChatCompletionClient) -> None:
        self._client = client

    def _parse_with_one_repair(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        response_model: type[_OntologyResponse] | type[_UnconstrainedResponse],
    ) -> tuple[_OntologyResponse | _UnconstrainedResponse, CompletionResult, list[dict[str, str | int | None]]]:
        result = self._client.complete(messages, response_schema)
        attempts = [_attempt_metadata(result)]
        try:
            parsed = response_model.model_validate(json.loads(result.content))
        except (json.JSONDecodeError, ValidationError):
            pass
        else:
            return parsed, result, attempts

        repair_result = self._client.complete(
            _repair_messages(messages, result.content),
            response_schema,
        )
        attempts.append(_attempt_metadata(repair_result))
        try:
            repaired = response_model.model_validate(
                json.loads(repair_result.content)
            )
        except (json.JSONDecodeError, ValidationError):
            pass
        else:
            return repaired, repair_result, attempts

        raise MalformedLLMResponseError(
            MalformedLLMFailureTrace(
                attempts=(result, repair_result),
            )
        )


class OntologyLLMExtractor(_BaseLLMExtractor):
    mode = ExtractionMode.ONTOLOGY_LLM
    prompt_version = ONTOLOGY_PROMPT_VERSION

    def extract(self, paper: PreparedPaper) -> RawExtraction:
        schema = _OntologyResponse.model_json_schema()
        parsed, result, attempts = self._parse_with_one_repair(
            messages=[{"role": "user", "content": ontology_prompt(paper.paper.abstract)}],
            response_schema=schema,
            response_model=_OntologyResponse,
        )
        assert isinstance(parsed, _OntologyResponse)
        return RawExtraction(
            paper_id=paper.paper.paper_id,
            mode=self.mode,
            model=result.model,
            prompt_version=self.prompt_version,
            entities=parsed.entities,
            findings=parsed.findings,
            raw_response=result.content,
            provider_metadata={"attempts": attempts},
        )


class UnconstrainedLLMExtractor(_BaseLLMExtractor):
    """Adapt triples with a fixed reproducible, non-calibrated baseline score."""

    mode = ExtractionMode.UNCONSTRAINED_LLM
    prompt_version = UNCONSTRAINED_PROMPT_VERSION

    def extract(self, paper: PreparedPaper) -> RawExtraction:
        schema = _UnconstrainedResponse.model_json_schema()
        parsed, result, attempts = self._parse_with_one_repair(
            messages=[{"role": "user", "content": unconstrained_prompt(paper.paper.abstract)}],
            response_schema=schema,
            response_model=_UnconstrainedResponse,
        )
        assert isinstance(parsed, _UnconstrainedResponse)
        findings = [
            RawFindingCandidate(
                finding_id=f"{paper.paper.paper_id}:triple:{index}",
                claim_text=f"{triple.subject} {triple.predicate} {triple.object}",
                evidence_sentence=_matching_sentence(triple.subject, triple.object, paper),
                # Reproducible adapter score for baseline comparison, not a
                # calibrated confidence supplied by the model.
                confidence=UNCONSTRAINED_BASELINE_CONFIDENCE,
            )
            for index, triple in enumerate(parsed.triples)
        ]
        return RawExtraction(
            paper_id=paper.paper.paper_id,
            mode=self.mode,
            model=result.model,
            prompt_version=self.prompt_version,
            findings=findings,
            raw_response=result.content,
            provider_metadata={
                "attempts": attempts,
                "confidence_policy": UNCONSTRAINED_BASELINE_CONFIDENCE_POLICY,
            },
        )
