from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)


class EntityType(StrEnum):
    RESEARCH_PROBLEM = "ResearchProblem"
    METHOD = "Method"
    DATASET = "Dataset"
    METRIC = "Metric"


class Direction(StrEnum):
    INCREASE = "increase"
    DECREASE = "decrease"
    OUTPERFORMS = "outperforms"
    EQUIVALENT = "equivalent"
    MIXED = "mixed"
    NOT_REPORTED = "not_reported"


class ExtractionMode(StrEnum):
    RULE = "rule"
    UNCONSTRAINED_LLM = "unconstrained_llm"
    ONTOLOGY_LLM = "ontology_llm"
    MOCK = "mock"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
    )

    def __init__(self, **values: object) -> None:
        error_title: str | None = None
        error_details: list[dict[str, object]] | None = None
        try:
            super().__init__(**values)
        except ValidationError as error:
            error_title = error.title
            error_details = error.errors(include_input=False)
        if error_title is not None and error_details is not None:
            raise ValidationError.from_exception_data(
                error_title,
                error_details,
            )


class PaperRecord(StrictModel):
    paper_id: str
    title: str
    abstract: str
    source: str
    doi: str | None = None
    year: int | None = None
    source_url: str | None = None


class EvidenceSpan(StrictModel):
    sentence_text: str
    sentence_index: int
    start_char: int
    end_char: int

    @model_validator(mode="after")
    def end_offset_follows_start_offset(self) -> "EvidenceSpan":
        if self.sentence_index < 0:
            raise ValueError("sentence_index must be nonnegative")
        if self.start_char < 0:
            raise ValueError("start_char must be nonnegative")
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class PreparedPaper(StrictModel):
    paper: PaperRecord
    sentences: list[EvidenceSpan]


class RawEntityCandidate(StrictModel):
    entity_id: str | None = None
    entity_type: str | None = None
    mention: str | None = None
    evidence_sentence: str | None = None
    confidence: float | None = None


class RawFindingCandidate(StrictModel):
    finding_id: str | None = None
    claim_text: str | None = None
    direction: str | None = None
    value: Decimal | None = None
    unit: str | None = None
    compared_with: str | None = None
    metric_id: str | None = None
    evidence_sentence: str | None = None
    confidence: float | None = None


class RawExtraction(StrictModel):
    paper_id: str
    mode: ExtractionMode
    model: str
    prompt_version: str
    entities: list[RawEntityCandidate] = []
    findings: list[RawFindingCandidate] = []
    raw_response: str | None = None
    provider_metadata: dict[str, JsonValue] = {}


class ResearchEntity(StrictModel):
    entity_id: str
    entity_type: EntityType
    mention: str
    canonical_name: str
    evidence: list[EvidenceSpan]

    @field_validator("evidence")
    @classmethod
    def requires_evidence(cls, value: list[EvidenceSpan]) -> list[EvidenceSpan]:
        if not value:
            raise ValueError("evidence must contain at least one span")
        return value


class Finding(StrictModel):
    finding_id: str
    claim_text: str
    direction: Direction | None = None
    value: Decimal | None = None
    unit: str | None = None
    compared_with: str | None = None
    metric_id: str | None = None
    evidence: list[EvidenceSpan]
    confidence: float

    @field_validator("evidence")
    @classmethod
    def requires_evidence(cls, value: list[EvidenceSpan]) -> list[EvidenceSpan]:
        if not value:
            raise ValueError("evidence must contain at least one span")
        return value

    @field_validator("confidence")
    @classmethod
    def confidence_is_a_probability(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return value


class ExtractionRun(StrictModel):
    run_id: str
    mode: ExtractionMode
    model: str
    prompt_version: str
    ontology_version: str
    schema_version: str
    started_at: datetime
    completed_at: datetime


class RejectedAssertion(StrictModel):
    paper_id: str
    raw_item: dict[str, JsonValue]
    reason_code: str
    reason_detail: str
    run_id: str


class ResearchExtraction(StrictModel):
    paper_id: str
    research_problems: list[ResearchEntity] = []
    methods: list[ResearchEntity] = []
    datasets: list[ResearchEntity] = []
    metrics: list[ResearchEntity] = []
    findings: list[Finding] = []
    run: ExtractionRun
    rejected_assertions: list[RejectedAssertion] = []
    raw_response: str | None = None
    provider_metadata: dict[str, JsonValue] = {}
