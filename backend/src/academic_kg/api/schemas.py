from typing import Literal

from pydantic import field_validator

from academic_kg.models import (
    ExtractionMode,
    ExtractionRun,
    Finding,
    ResearchEntity,
    ResearchExtraction,
    StrictModel,
)


class CollectionRequest(StrictModel):
    query: str
    limit: int = 10

    @field_validator("query")
    @classmethod
    def query_is_not_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must not be blank")
        return normalized

    @field_validator("limit")
    @classmethod
    def collection_limit_is_bounded(cls, value: int) -> int:
        if not 1 <= value <= 100:
            raise ValueError("limit must be between 1 and 100")
        return value


class ExtractionRequest(StrictModel):
    mode: ExtractionMode
    paper_ids: list[str] | None = None

    @field_validator("paper_ids")
    @classmethod
    def paper_ids_are_unique_and_non_blank(
        cls,
        value: list[str] | None,
    ) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("paper_ids must not be empty")
        normalized = [paper_id.strip() for paper_id in value]
        if any(not paper_id for paper_id in normalized):
            raise ValueError("paper_ids must not contain blank IDs")
        if len(set(normalized)) != len(normalized):
            raise ValueError("paper_ids must not contain duplicates")
        return normalized


class ExtractionRunResponse(StrictModel):
    run_id: str
    status: Literal["completed"]
    accepted_count: int
    rejected_count: int


class PublicResearchExtraction(StrictModel):
    """Evidence-bearing extraction content with protected trace fields removed."""

    paper_id: str
    research_problems: list[ResearchEntity]
    methods: list[ResearchEntity]
    datasets: list[ResearchEntity]
    metrics: list[ResearchEntity]
    findings: list[Finding]
    run: ExtractionRun
    rejected_count: int

    @classmethod
    def from_domain(
        cls,
        extraction: ResearchExtraction,
    ) -> "PublicResearchExtraction":
        return cls(
            paper_id=extraction.paper_id,
            research_problems=extraction.research_problems,
            methods=extraction.methods,
            datasets=extraction.datasets,
            metrics=extraction.metrics,
            findings=extraction.findings,
            run=extraction.run,
            rejected_count=len(extraction.rejected_assertions),
        )


class EvaluationRequest(StrictModel):
    gold_run_id: str
    predicted_run_id: str

    @field_validator("gold_run_id", "predicted_run_id")
    @classmethod
    def run_id_is_not_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("run IDs must not be blank")
        return normalized


class HealthResponse(StrictModel):
    status: Literal["ok"]
