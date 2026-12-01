import json

import httpx
import pytest

from academic_kg.config import Settings
from academic_kg.models import (
    Direction,
    EntityType,
    ExtractionMode,
    PaperRecord,
    PreparedPaper,
)
from academic_kg.preprocessing.sentences import prepare_paper


@pytest.fixture
def sample_prepared_paper() -> PreparedPaper:
    return prepare_paper(
        PaperRecord(
            paper_id="sample-001",
            title="Ontology-Guided Scientific Relation Extraction",
            abstract=(
                "We introduce an ontology-guided scientific relation extraction system. "
                "It improves F1 by 4.2 points over a lexical baseline."
            ),
            source="sample",
            year=2024,
        )
    )


def test_mock_extractor_returns_traceable_candidates(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.mock import MockExtractor

    extraction = MockExtractor().extract(sample_prepared_paper)

    assert extraction.paper_id == "sample-001"
    assert extraction.mode is ExtractionMode.MOCK
    assert extraction.entities
    assert extraction.findings[0].evidence_sentence
    assert extraction.raw_response is None
    assert extraction.model == "deterministic-mock"
    assert extraction.prompt_version == "mock-v1"
    sample_sentences = [span.sentence_text for span in sample_prepared_paper.sentences]
    assert all(
        candidate.evidence_sentence in sample_sentences
        for candidate in [*extraction.entities, *extraction.findings]
    )


def test_mock_extractor_returns_no_candidates_for_unknown_paper() -> None:
    from academic_kg.extraction.mock import MockExtractor

    paper = prepare_paper(
        PaperRecord(
            paper_id="not-a-sample",
            title="Unknown",
            abstract="We introduce a system.",
            source="test",
        )
    )

    extraction = MockExtractor().extract(paper)

    assert extraction.entities == []
    assert extraction.findings == []


def test_rule_extractor_finds_conservative_entities_and_outperformance() -> None:
    from academic_kg.extraction.rules import RuleExtractor

    paper = prepare_paper(
        PaperRecord(
            paper_id="rules-001",
            title="Rule extraction example",
            abstract=(
                "We propose OntoExtract for scientific relation extraction. "
                "We evaluate on SciERC using F1. "
                "OntoExtract outperforms the rule baseline by 4.2 percentage points."
            ),
            source="test",
        )
    )

    extraction = RuleExtractor().extract(paper)
    mentions = {(candidate.entity_type, candidate.mention) for candidate in extraction.entities}

    assert (EntityType.METHOD, "OntoExtract") in mentions
    assert (EntityType.DATASET, "SciERC") in mentions
    assert (EntityType.METRIC, "F1") in mentions
    assert extraction.findings[0].direction == Direction.OUTPERFORMS
    assert all(
        candidate.evidence_sentence in [span.sentence_text for span in paper.sentences]
        for candidate in [*extraction.entities, *extraction.findings]
    )


def test_chat_completion_client_posts_openai_structured_output_request() -> None:
    from academic_kg.extraction.llm import ChatCompletionClient

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {
            "model": "test-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "extract"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "research_extraction",
                    "strict": True,
                    "schema": {},
                },
            },
        }
        return httpx.Response(
            200,
            json={
                "model": "test-model-2026-07-30",
                "choices": [{"message": {"content": "{\"entities\": []}"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    client = ChatCompletionClient(
        Settings(
            llm_base_url="https://provider.example/v1",
            llm_api_key="test-key",
            llm_model="test-model",
            llm_response_format="json_schema",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    result = client.complete(
        messages=[{"role": "user", "content": "extract"}],
        response_schema={},
    )

    assert result.content == '{"entities": []}'
    assert result.model == "test-model-2026-07-30"
    assert result.usage.prompt_tokens == 12
    assert result.usage.completion_tokens == 7


def test_chat_completion_client_uses_deepseek_json_object_mode_by_default() -> None:
    from academic_kg.extraction.llm import ChatCompletionClient

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/chat/completions"
        assert json.loads(request.content) == {
            "model": "deepseek-v4-pro",
            "temperature": 0,
            "messages": [{"role": "user", "content": "Return JSON."}],
            "response_format": {"type": "json_object"},
        }
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4-pro",
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            },
        )

    client = ChatCompletionClient(
        Settings(llm_api_key="test-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    client.complete(messages=[{"role": "user", "content": "Return JSON."}], response_schema={"unused": True})


@pytest.mark.parametrize("llm_api_key", [None, "", "   "])
def test_chat_completion_client_requires_api_key_before_http_request(
    llm_api_key: str | None,
) -> None:
    from academic_kg.extraction.llm import ChatCompletionClient, MissingCredentialError

    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(500)

    client = ChatCompletionClient(
        Settings(llm_api_key=llm_api_key),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(MissingCredentialError, match="LLM_API_KEY is required for real LLM modes"):
        client.complete(messages=[{"role": "user", "content": "extract"}], response_schema={})

    assert request_count == 0


def test_chat_completion_client_rejects_malformed_provider_envelope_safely() -> None:
    from academic_kg.extraction.llm import (
        ChatCompletionClient,
        MalformedProviderResponseError,
    )

    secret = "malformed-envelope-secret-must-not-leak"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"debug": secret, "choices": []})

    client = ChatCompletionClient(
        Settings(llm_api_key="test-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(MalformedProviderResponseError) as caught:
        client.complete(
            messages=[{"role": "user", "content": "extract"}],
            response_schema={},
        )

    assert str(caught.value) == "model provider returned an invalid response"
    assert secret not in str(caught.value)


def test_ontology_extractor_repairs_one_malformed_response_and_preserves_attempts(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.llm import ChatCompletionClient, OntologyLLMExtractor

    requests: list[dict[str, object]] = []
    responses = iter(
        [
            "{not valid json",
            json.dumps(
                {
                    "entities": [
                        {
                            "entity_id": "sample-001:entity:0",
                            "entity_type": "Method",
                            "mention": "ontology-guided scientific relation extraction system",
                            "evidence_sentence": "We introduce an ontology-guided scientific relation extraction system.",
                            "confidence": 0.9,
                        }
                    ],
                    "findings": [],
                }
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": next(responses)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = ChatCompletionClient(
        Settings(llm_api_key="test-key", llm_model="test-model"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    extraction = OntologyLLMExtractor(client).extract(sample_prepared_paper)

    assert len(requests) == 2
    ontology_prompt = requests[0]["messages"]
    assert ontology_prompt[0]["role"] == "user"
    assert all(
        required_text in ontology_prompt[0]["content"]
        for required_text in (
            "ResearchProblem",
            "Method",
            "Dataset",
            "Metric",
            "entity_id",
            "finding_id",
            "evidence_sentence",
            "copied verbatim",
            "increase",
            "decrease",
            "outperforms",
            "equivalent",
            "mixed",
            "not_reported",
            '{"entities": [], "findings": []}',
            "Example:",
            "Do not add implicit knowledge",
        )
    )
    repair_prompt = requests[1]["messages"]
    assert repair_prompt[: len(ontology_prompt)] == ontology_prompt
    assert repair_prompt[len(ontology_prompt) :] == [
        {"role": "assistant", "content": "{not valid json"},
        {
            "role": "user",
            "content": (
                "That response was not valid JSON for the required schema. "
                "Return the corrected JSON object only, with no other text."
            ),
        },
    ]
    assert extraction.entities[0].mention == "ontology-guided scientific relation extraction system"
    assert extraction.provider_metadata["attempts"] == [
        {
            "model": "test-model",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "raw_response": "{not valid json",
        },
        {
            "model": "test-model",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "raw_response": extraction.raw_response,
        },
    ]


def test_unconstrained_extractor_pipeline_uses_fixed_confidence_and_validates_evidence(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.llm import ChatCompletionClient, UnconstrainedLLMExtractor
    from academic_kg.extraction.pipeline import ExtractionPipeline

    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "triples": [
                                        {
                                            "subject": "F1",
                                            "predicate": "improves_by",
                                            "object": "lexical baseline",
                                        },
                                        {
                                            "subject": "unseen method",
                                            "predicate": "outperforms",
                                            "object": "unseen baseline",
                                        },
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 6},
            },
        )

    client = ChatCompletionClient(
        Settings(llm_api_key="test-key", llm_model="test-model"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    extraction = ExtractionPipeline().run(
        sample_prepared_paper,
        UnconstrainedLLMExtractor(client),
    )

    assert extraction.run.mode is ExtractionMode.UNCONSTRAINED_LLM
    unconstrained_prompt = requests[0]["messages"][0]["content"]
    assert "subject-predicate-object" in unconstrained_prompt
    assert '{"triples": [{"subject": "...", "predicate": "...", "object": "..."}]}' in unconstrained_prompt
    assert "ResearchProblem" not in unconstrained_prompt
    assert "evidence_sentence" not in unconstrained_prompt
    assert extraction.findings[0].claim_text == "F1 improves_by lexical baseline"
    assert extraction.findings[0].confidence == 0.5
    assert extraction.findings[0].evidence[0].sentence_text == (
        "It improves F1 by 4.2 points over a lexical baseline."
    )
    assert extraction.provider_metadata["confidence_policy"] == (
        "fixed_unconstrained_baseline_0.5"
    )
    assert len(extraction.rejected_assertions) == 1
    assert extraction.rejected_assertions[0].reason_code == "schema_invalid"
    assert extraction.rejected_assertions[0].reason_detail == (
        "evidence_sentence is required"
    )
    assert extraction.rejected_assertions[0].raw_item["evidence_sentence"] is None


def test_ontology_extractor_raises_typed_error_after_one_failed_repair(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.llm import (
        ChatCompletionClient,
        MalformedLLMFailureTrace,
        MalformedLLMResponseError,
        OntologyLLMExtractor,
    )

    request_count = 0
    first_secret = "first-malformed-response-secret"
    second_secret = "second-malformed-response-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        content = (
            f"{{invalid {first_secret}"
            if request_count == 1
            else f"{{invalid {second_secret}"
        )
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    client = ChatCompletionClient(
        Settings(llm_api_key="test-key", llm_model="test-model"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(MalformedLLMResponseError) as caught:
        OntologyLLMExtractor(client).extract(sample_prepared_paper)

    assert request_count == 2
    assert isinstance(caught.value.trace, MalformedLLMFailureTrace)
    assert tuple(
        attempt.content for attempt in caught.value.trace.attempts
    ) == (
        f"{{invalid {first_secret}",
        f"{{invalid {second_secret}",
    )
    assert str(caught.value) == (
        "model output remained invalid after one repair attempt"
    )
    assert first_secret not in str(caught.value)
    assert second_secret not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_ontology_extractor_repairs_one_validation_error(
    sample_prepared_paper: PreparedPaper,
) -> None:
    from academic_kg.extraction.llm import ChatCompletionClient, OntologyLLMExtractor

    request_count = 0
    responses = iter(
        [
            json.dumps({"entities": [{"entity_id": 9}], "findings": []}),
            json.dumps({"entities": [], "findings": []}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": next(responses)}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    client = ChatCompletionClient(
        Settings(llm_api_key="test-key", llm_model="test-model"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    extraction = OntologyLLMExtractor(client).extract(sample_prepared_paper)

    assert request_count == 2
    assert extraction.entities == []
    assert extraction.provider_metadata["attempts"][0]["raw_response"] == '{"entities": [{"entity_id": 9}], "findings": []}'
