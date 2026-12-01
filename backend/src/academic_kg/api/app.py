from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from academic_kg.api.dependencies import get_repository, memory_repository
from academic_kg.api.schemas import (
    CollectionRequest,
    EvaluationRequest,
    ExtractionRequest,
    ExtractionRunResponse,
    HealthResponse,
    PublicResearchExtraction,
)
from academic_kg.collection.sample import SamplePaperSource
from academic_kg.collection.semantic_scholar import SemanticScholarCollector
from academic_kg.config import Settings, get_settings
from academic_kg.evaluation import EvaluationSummary, evaluate
from academic_kg.extraction.embeddings import (
    EmbeddingProviderError,
    MissingEmbeddingCredentialError,
)
from academic_kg.extraction.llm import (
    ChatCompletionClient,
    MalformedLLMResponseError,
    MalformedProviderResponseError,
    MissingCredentialError,
    OntologyLLMExtractor,
    UnconstrainedLLMExtractor,
)
from academic_kg.extraction.mock import MockExtractor
from academic_kg.extraction.pipeline import (
    ExtractionPipeline,
    RawExtractionPaperMismatchError,
)
from academic_kg.extraction.rules import RuleExtractor
from academic_kg.graph.base import GraphRepository, GraphSlice
from academic_kg.graph.neo4j import Neo4jGraphRepository
from academic_kg.models import (
    EntityType,
    ExtractionMode,
    Finding,
    PaperRecord,
    ResearchExtraction,
)
from academic_kg.preprocessing.sentences import prepare_paper


_DEFAULT_SAMPLE_PATH = (
    Path(__file__).resolve().parents[4] / "data" / "sample_abstracts.jsonl"
)


def _accepted_count(extraction: ResearchExtraction) -> int:
    return sum(
        len(items)
        for items in (
            extraction.research_problems,
            extraction.methods,
            extraction.datasets,
            extraction.metrics,
            extraction.findings,
        )
    )


def _sample_path(settings: Settings) -> Path:
    return settings.sample_data_path or _DEFAULT_SAMPLE_PATH


def _extractor(mode: ExtractionMode, settings: Settings):
    if mode is ExtractionMode.MOCK:
        return MockExtractor()
    if mode is ExtractionMode.RULE:
        return RuleExtractor()
    client = ChatCompletionClient(settings)
    if mode is ExtractionMode.ONTOLOGY_LLM:
        return OntologyLLMExtractor(client)
    if mode is ExtractionMode.UNCONSTRAINED_LLM:
        return UnconstrainedLLMExtractor(client)
    raise ValueError(f"unsupported extraction mode: {mode}")


def create_app(
    *,
    settings: Settings | None = None,
    repository: GraphRepository | None = None,
) -> FastAPI:
    configured_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        owns_repository = repository is None
        selected_repository = repository
        if selected_repository is None:
            if configured_settings.graph_backend == "memory":
                selected_repository = memory_repository()
                owns_repository = False
            else:
                selected_repository = Neo4jGraphRepository.from_settings(
                    configured_settings
                )
        application.state.repository = selected_repository
        application.state.settings = configured_settings
        try:
            yield
        finally:
            if owns_repository:
                selected_repository.close()

    application = FastAPI(
        title="Academic Knowledge Graph API",
        version="0.1.0",
        lifespan=lifespan,
    )
    cors_origins = [
        origin.strip()
        for origin in configured_settings.backend_cors_origins.split(",")
        if origin.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def available_repository(
        candidate: Annotated[GraphRepository, Depends(get_repository)],
    ) -> GraphRepository:
        if not candidate.health():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="graph repository unavailable",
            )
        return candidate

    Repository = Annotated[GraphRepository, Depends(available_repository)]

    @application.get("/health", response_model=HealthResponse)
    def health(repository: Repository) -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get("/papers", response_model=list[PaperRecord])
    def papers(repository: Repository) -> list[PaperRecord]:
        return repository.list_papers()

    @application.post(
        "/papers/import-sample",
        response_model=list[PaperRecord],
        status_code=status.HTTP_201_CREATED,
    )
    def import_sample(repository: Repository) -> list[PaperRecord]:
        imported = SamplePaperSource().load(_sample_path(configured_settings))
        repository.save_papers(imported)
        return imported

    @application.post(
        "/papers/collect",
        response_model=list[PaperRecord],
        status_code=status.HTTP_201_CREATED,
    )
    def collect_papers(
        request: CollectionRequest,
        repository: Repository,
    ) -> list[PaperRecord]:
        try:
            collected = SemanticScholarCollector(
                settings=configured_settings
            ).search(
                request.query,
                request.limit,
            )
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="collection service unavailable",
            ) from None
        except (KeyError, TypeError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="collection service returned an invalid response",
            ) from None
        repository.save_papers(collected)
        return collected

    @application.post(
        "/extractions/run",
        response_model=ExtractionRunResponse,
    )
    def run_extraction(
        request: ExtractionRequest,
        repository: Repository,
    ) -> ExtractionRunResponse:
        papers_by_id = {
            paper.paper_id: paper for paper in repository.list_papers()
        }
        if request.paper_ids is None:
            selected_papers = list(papers_by_id.values())
        else:
            missing = [
                paper_id
                for paper_id in request.paper_ids
                if paper_id not in papers_by_id
            ]
            if missing:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={"missing_paper_ids": missing},
                )
            selected_papers = [
                papers_by_id[paper_id] for paper_id in request.paper_ids
            ]
        if not selected_papers:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="no papers are available for extraction",
            )

        run_id = str(uuid4())
        accepted_count = 0
        rejected_count = 0
        try:
            extractor = _extractor(request.mode, configured_settings)
            pipeline = ExtractionPipeline.from_settings(configured_settings)
            for paper in selected_papers:
                extraction = pipeline.run(
                    prepare_paper(paper),
                    extractor,
                    run_id=run_id,
                )
                repository.upsert(paper, extraction)
                accepted_count += _accepted_count(extraction)
                rejected_count += len(extraction.rejected_assertions)
        except (
            EmbeddingProviderError,
            MissingCredentialError,
            MissingEmbeddingCredentialError,
            httpx.HTTPError,
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="model service unavailable",
            ) from None
        except (
            MalformedLLMResponseError,
            MalformedProviderResponseError,
            RawExtractionPaperMismatchError,
        ):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="model provider returned an invalid response",
            ) from None
        return ExtractionRunResponse(
            run_id=run_id,
            status="completed",
            accepted_count=accepted_count,
            rejected_count=rejected_count,
        )

    @application.get(
        "/extractions/{run_id}",
        response_model=list[PublicResearchExtraction],
    )
    def extraction_run(
        run_id: str,
        repository: Repository,
    ) -> list[PublicResearchExtraction]:
        extractions = repository.get_run(run_id)
        if not extractions:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="extraction run not found",
            )
        return [
            PublicResearchExtraction.from_domain(extraction)
            for extraction in extractions
        ]

    @application.get("/graph", response_model=GraphSlice)
    def graph(
        repository: Repository,
        paper_ids: Annotated[list[str] | None, Query()] = None,
        entity_types: Annotated[list[EntityType] | None, Query()] = None,
        min_confidence: Annotated[float, Query(ge=0, le=1)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 500,
    ) -> GraphSlice:
        return repository.graph_slice(
            paper_ids,
            entity_types,
            min_confidence,
            limit,
        )

    @application.get(
        "/papers/{paper_id}/findings",
        response_model=list[Finding],
    )
    def paper_findings(
        paper_id: str,
        repository: Repository,
    ) -> list[Finding]:
        if paper_id not in {
            paper.paper_id for paper in repository.list_papers()
        }:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="paper not found",
            )
        return repository.findings_for_paper(paper_id)

    @application.post("/evaluation/run", response_model=EvaluationSummary)
    def run_evaluation(
        request: EvaluationRequest,
        repository: Repository,
    ) -> EvaluationSummary:
        gold = repository.get_run(request.gold_run_id)
        predicted = repository.get_run(request.predicted_run_id)
        missing = [
            run_id
            for run_id, values in (
                (request.gold_run_id, gold),
                (request.predicted_run_id, predicted),
            )
            if not values
        ]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"missing_run_ids": missing},
            )
        try:
            return evaluate(gold, predicted)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="evaluation inputs are invalid",
            ) from None

    return application


app = create_app()
