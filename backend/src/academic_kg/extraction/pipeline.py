import math
from copy import deepcopy
from datetime import datetime, timezone
from typing import NoReturn
from uuid import uuid4

import httpx

from academic_kg.config import Settings
from academic_kg.extraction.base import Extractor
from academic_kg.extraction.embeddings import OpenAIEmbeddingClient
from academic_kg.extraction.evidence import (
    align_evidence,
    evidence_supports_claim,
    evidence_supports_mention,
)
from academic_kg.extraction.normalizer import EntityNormalizer
from academic_kg.extraction.ontology import (
    ENTITY_COLLECTIONS,
    ONTOLOGY_VERSION,
    SCHEMA_VERSION,
    parse_direction,
    parse_entity_type,
    validate_entity_reference,
)
from academic_kg.models import (
    EntityType,
    ExtractionRun,
    Finding,
    JsonValue,
    PreparedPaper,
    RawEntityCandidate,
    RawFindingCandidate,
    RejectedAssertion,
    ResearchEntity,
    ResearchExtraction,
)


class _CandidateRejected(ValueError):
    def __init__(self, reason_code: str, reason_detail: str) -> None:
        super().__init__(reason_detail)
        self.reason_code = reason_code
        self.reason_detail = reason_detail


class RawExtractionPaperMismatchError(ValueError):
    """Raised when an extractor returns candidates for a different paper."""


def _reject(reason_code: str, reason_detail: str) -> NoReturn:
    raise _CandidateRejected(reason_code, reason_detail)


def _required_text(value: str | None, field_name: str) -> str:
    if value is None or not value.strip():
        _reject("schema_invalid", f"{field_name} is required")
    return value


def _validate_confidence(value: float | None, *, required: bool) -> None:
    if value is None:
        if required:
            _reject("schema_invalid", "confidence is required")
        return
    if not math.isfinite(value) or not 0 <= value <= 1:
        _reject("schema_invalid", "confidence must be between 0 and 1")


def _raw_item(
    candidate: RawEntityCandidate | RawFindingCandidate,
) -> dict[str, JsonValue]:
    return candidate.model_dump(mode="json")


class ExtractionPipeline:
    """Validate untrusted candidates into evidence-backed graph assertions."""

    def __init__(self, normalizer: EntityNormalizer | None = None) -> None:
        self._normalizer = normalizer or EntityNormalizer()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        embedding_http_client: httpx.Client | None = None,
    ) -> "ExtractionPipeline":
        embedding_client = None
        if settings.embedding_enabled:
            embedding_client = OpenAIEmbeddingClient(
                settings,
                http_client=embedding_http_client,
            )
        return cls(
            EntityNormalizer(
                embedding_client=embedding_client,
                embedding_similarity_threshold=(
                    settings.embedding_similarity_threshold
                ),
            )
        )

    def run(
        self,
        paper: PreparedPaper,
        extractor: Extractor,
        run_id: str | None = None,
    ) -> ResearchExtraction:
        started_at = datetime.now(timezone.utc)
        trace_snapshot = self._normalizer.trace_snapshot()
        raw = extractor.extract(paper)
        if raw.paper_id != paper.paper.paper_id:
            raise RawExtractionPaperMismatchError(
                "extractor returned a result for a different paper"
            )
        effective_run_id = run_id if run_id is not None else str(uuid4())
        collections: dict[str, list[ResearchEntity]] = {
            collection: [] for collection in ENTITY_COLLECTIONS.values()
        }
        findings: list[Finding] = []
        rejections: list[RejectedAssertion] = []
        accepted_entity_types: dict[str, EntityType] = {}
        accepted_finding_ids: set[str] = set()

        def record_rejection(
            candidate: RawEntityCandidate | RawFindingCandidate,
            rejected: _CandidateRejected,
        ) -> None:
            rejections.append(
                RejectedAssertion(
                    paper_id=paper.paper.paper_id,
                    raw_item=_raw_item(candidate),
                    reason_code=rejected.reason_code,
                    reason_detail=rejected.reason_detail,
                    run_id=effective_run_id,
                )
            )

        for candidate in raw.entities:
            try:
                entity = self._accept_entity(
                    candidate,
                    paper,
                    self._normalizer,
                    accepted_entity_types,
                )
            except _CandidateRejected as rejected:
                record_rejection(candidate, rejected)
                continue

            collections[ENTITY_COLLECTIONS[entity.entity_type]].append(entity)
            accepted_entity_types[entity.entity_id] = entity.entity_type

        for candidate in raw.findings:
            try:
                finding = self._accept_finding(
                    candidate,
                    paper,
                    accepted_entity_types,
                    accepted_finding_ids,
                )
            except _CandidateRejected as rejected:
                record_rejection(candidate, rejected)
                continue

            findings.append(finding)
            accepted_finding_ids.add(finding.finding_id)

        completed_at = datetime.now(timezone.utc)
        provider_metadata = deepcopy(raw.provider_metadata)
        provider_metadata["normalization"] = self._normalizer.trace_since(
            trace_snapshot
        )
        return ResearchExtraction(
            paper_id=paper.paper.paper_id,
            research_problems=collections["research_problems"],
            methods=collections["methods"],
            datasets=collections["datasets"],
            metrics=collections["metrics"],
            findings=findings,
            run=ExtractionRun(
                run_id=effective_run_id,
                mode=raw.mode,
                model=raw.model,
                prompt_version=raw.prompt_version,
                ontology_version=ONTOLOGY_VERSION,
                schema_version=SCHEMA_VERSION,
                started_at=started_at,
                completed_at=completed_at,
            ),
            rejected_assertions=rejections,
            raw_response=raw.raw_response,
            provider_metadata=provider_metadata,
        )

    @staticmethod
    def _accept_entity(
        candidate: RawEntityCandidate,
        paper: PreparedPaper,
        normalizer: EntityNormalizer,
        accepted_entity_types: dict[str, EntityType],
    ) -> ResearchEntity:
        entity_id = _required_text(candidate.entity_id, "entity_id")
        raw_entity_type = _required_text(candidate.entity_type, "entity_type")
        mention = _required_text(candidate.mention, "mention")
        evidence_sentence = _required_text(
            candidate.evidence_sentence,
            "evidence_sentence",
        )
        _validate_confidence(candidate.confidence, required=False)

        entity_type = parse_entity_type(raw_entity_type)
        if entity_type is None:
            _reject(
                "ontology_invalid",
                f"entity_type {raw_entity_type!r} is not permitted",
            )
        if entity_id in accepted_entity_types:
            _reject("schema_invalid", f"duplicate entity_id {entity_id!r}")

        evidence = align_evidence(evidence_sentence, paper)
        if evidence is None:
            _reject(
                "evidence_not_found",
                "evidence_sentence does not match a complete prepared sentence",
            )
        try:
            canonical_name = normalizer.canonicalize(
                entity_type,
                mention,
                entity_id,
            )
        except ValueError as error:
            _reject("schema_invalid", f"mention cannot be normalized: {error}")
        if not evidence_supports_mention(mention, evidence.sentence_text):
            _reject(
                "evidence_not_supporting",
                "evidence_sentence does not support the entity mention",
            )

        return ResearchEntity(
            entity_id=entity_id,
            entity_type=entity_type,
            mention=mention,
            canonical_name=canonical_name,
            evidence=[evidence],
        )

    @staticmethod
    def _accept_finding(
        candidate: RawFindingCandidate,
        paper: PreparedPaper,
        accepted_entity_types: dict[str, EntityType],
        accepted_finding_ids: set[str],
    ) -> Finding:
        finding_id = _required_text(candidate.finding_id, "finding_id")
        claim_text = _required_text(candidate.claim_text, "claim_text")
        evidence_sentence = _required_text(
            candidate.evidence_sentence,
            "evidence_sentence",
        )
        _validate_confidence(candidate.confidence, required=True)
        if finding_id in accepted_finding_ids:
            _reject("schema_invalid", f"duplicate finding_id {finding_id!r}")

        direction = parse_direction(candidate.direction)
        if candidate.direction is not None and direction is None:
            _reject(
                "ontology_invalid",
                f"direction {candidate.direction!r} is not permitted",
            )

        evidence = align_evidence(evidence_sentence, paper)
        if evidence is None:
            _reject(
                "evidence_not_found",
                "evidence_sentence does not match a complete prepared sentence",
            )
        if not evidence_supports_claim(claim_text, evidence.sentence_text):
            _reject(
                "evidence_not_supporting",
                "evidence_sentence does not support the finding claim",
            )

        for field_name, reference, expected_type in (
            ("compared_with", candidate.compared_with, EntityType.METHOD),
            ("metric_id", candidate.metric_id, EntityType.METRIC),
        ):
            reference_error = validate_entity_reference(
                reference,
                expected_type,
                accepted_entity_types,
            )
            if reference_error is not None:
                _reject(
                    "unknown_entity_ref",
                    f"{field_name}: {reference_error}",
                )

        return Finding(
            finding_id=finding_id,
            claim_text=claim_text,
            direction=direction,
            value=candidate.value,
            unit=candidate.unit,
            compared_with=candidate.compared_with,
            metric_id=candidate.metric_id,
            evidence=[evidence],
            confidence=candidate.confidence,
        )
