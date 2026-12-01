from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from academic_kg.config import Settings
from academic_kg.models import (
    Direction,
    EntityType,
    EvidenceSpan,
    ExtractionMode,
    ExtractionRun,
    Finding,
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


def _assert_validation_chain_hides_secrets(
    error: ValidationError,
    *secrets: str,
) -> None:
    assert error.__cause__ is None
    assert error.__context__ is None
    for item in _exception_chain(error):
        if isinstance(item, ValidationError):
            rendered = (
                str(item),
                repr(item),
                repr(item.errors()),
                item.json(),
            )
            for secret in secrets:
                assert all(secret not in value for value in rendered)


def test_evidence_span_rejects_inverted_offsets() -> None:
    with pytest.raises(ValidationError):
        EvidenceSpan(
            sentence_text="Evidence.",
            sentence_index=0,
            start_char=9,
            end_char=2,
        )


@pytest.mark.parametrize(
    ("sentence_index", "start_char", "end_char"),
    [
        (-1, 0, 1),
        (0, -1, 1),
        (0, 1, 1),
    ],
)
def test_evidence_span_rejects_invalid_coordinates(
    sentence_index: int,
    start_char: int,
    end_char: int,
) -> None:
    with pytest.raises(ValidationError):
        EvidenceSpan(
            sentence_text="Evidence.",
            sentence_index=sentence_index,
            start_char=start_char,
            end_char=end_char,
        )


def test_finding_requires_at_least_one_evidence_span() -> None:
    with pytest.raises(ValidationError):
        Finding(
            finding_id="f-1",
            claim_text="The method improves F1.",
            direction=Direction.OUTPERFORMS,
            value=Decimal("4.2"),
            unit="percentage points",
            compared_with=None,
            metric_id=None,
            evidence=[],
            confidence=0.9,
        )


def test_extraction_run_is_versioned() -> None:
    now = datetime.now(timezone.utc)
    run = ExtractionRun(
        run_id="run-1",
        mode=ExtractionMode.MOCK,
        model="deterministic-mock",
        prompt_version="mock-v1",
        ontology_version="1.0.0",
        schema_version="1.0.0",
        started_at=now,
        completed_at=now,
    )
    assert run.ontology_version == "1.0.0"
    assert EntityType.METHOD.value == "Method"


def test_settings_default_to_deepseek_json_output_mode() -> None:
    settings = Settings()

    assert settings.llm_base_url == "https://api.deepseek.com"
    assert settings.llm_model == "deepseek-v4-pro"
    assert settings.llm_response_format == "json_object"


def test_settings_default_to_optional_chatanywhere_embeddings() -> None:
    settings = Settings(_env_file=None)

    assert settings.embedding_enabled is False
    assert settings.embedding_base_url == "https://api.chatanywhere.tech/v1"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_timeout_seconds == 30
    assert settings.embedding_similarity_threshold == 0.86


def test_enabled_embeddings_require_their_own_key() -> None:
    with pytest.raises(ValidationError, match="EMBEDDING_API_KEY"):
        Settings(
            _env_file=None,
            llm_api_key="chat-secret",
            embedding_enabled=True,
            embedding_api_key=None,
        )


def test_settings_do_not_serialize_chat_or_embedding_secrets() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key="chat-secret",
        embedding_api_key="embedding-secret",
    )

    rendered = f"{settings!r}\n{settings.model_dump_json()}"
    assert "chat-secret" not in rendered
    assert "embedding-secret" not in rendered


@pytest.mark.parametrize("embedding_api_key", ["", "   "])
def test_enabled_embeddings_reject_blank_keys_without_leaking_credentials(
    embedding_api_key: str,
) -> None:
    chat_secret = "chat-secret-that-must-not-leak"

    with pytest.raises(ValidationError, match="EMBEDDING_API_KEY") as caught:
        Settings(
            _env_file=None,
            llm_api_key=chat_secret,
            embedding_enabled=True,
            embedding_api_key=embedding_api_key,
        )

    rendered = f"{caught.value!r}\n{caught.value}"
    assert chat_secret not in rendered


def test_settings_validation_errors_hide_chat_and_embedding_secrets() -> None:
    chat_secret = "chat-secret-that-must-not-leak"
    embedding_secret = "embedding-secret-that-must-not-leak"

    with pytest.raises(ValidationError) as caught:
        Settings(
            _env_file=None,
            llm_api_key={"secret": chat_secret},  # type: ignore[arg-type]
            embedding_api_key={"secret": embedding_secret},  # type: ignore[arg-type]
        )

    _assert_validation_chain_hides_secrets(
        caught.value,
        chat_secret,
        embedding_secret,
    )


def test_strict_domain_model_validation_errors_hide_input_values() -> None:
    secret = "strict-model-input-secret-must-not-leak"

    with pytest.raises(ValidationError) as caught:
        EvidenceSpan(
            sentence_text={"secret": secret},  # type: ignore[arg-type]
            sentence_index=0,
            start_char=0,
            end_char=1,
        )

    _assert_validation_chain_hides_secrets(caught.value, secret)


@pytest.mark.parametrize("embedding_api_key", [None, "", "   "])
def test_embedding_credential_validation_error_hides_structured_inputs(
    embedding_api_key: str | None,
) -> None:
    chat_secret = "chat-secret-that-must-not-leak"
    embedding_secret = "embedding-secret-that-must-not-leak"

    with pytest.raises(ValidationError, match="EMBEDDING_API_KEY") as caught:
        Settings(
            _env_file=None,
            llm_api_key=chat_secret,
            semantic_scholar_api_key=embedding_secret,
            embedding_enabled=True,
            embedding_api_key=embedding_api_key,
        )

    _assert_validation_chain_hides_secrets(
        caught.value,
        chat_secret,
        embedding_secret,
    )
