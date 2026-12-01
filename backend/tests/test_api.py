from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from academic_kg.config import Settings
from academic_kg.models import (
    ExtractionMode,
    ExtractionRun,
    PaperRecord,
    RejectedAssertion,
    ResearchExtraction,
)


@pytest.fixture
def repository():
    from academic_kg.graph.memory import MemoryGraphRepository

    return MemoryGraphRepository()


@pytest.fixture
def client(repository) -> TestClient:
    from academic_kg.api.app import create_app

    app = create_app(
        settings=Settings(_env_file=None, graph_backend="memory"),
        repository=repository,
    )
    with TestClient(app) as test_client:
        yield test_client


def test_sample_workflow(client: TestClient) -> None:
    """Catches an offline sample path that imports but cannot reach a graph."""
    imported = client.post("/papers/import-sample")
    assert imported.status_code == 201
    assert len(imported.json()) == 3

    run = client.post("/extractions/run", json={"mode": "mock"})
    assert run.status_code == 200
    assert run.json()["accepted_count"] == 11
    assert run.json()["rejected_count"] == 0

    graph = client.get("/graph").json()
    assert graph["nodes"]
    assert any(edge["relation"] == "SUPPORTED_BY" for edge in graph["edges"])

    stored = client.get(f"/extractions/{run.json()['run_id']}")
    assert stored.status_code == 200
    assert len(stored.json()) == 3
    findings = client.get("/papers/sample-001/findings")
    assert findings.status_code == 200
    assert findings.json()[0]["evidence"][0]["start_char"] == 71


def test_invalid_mode_and_missing_run_are_client_errors(client: TestClient) -> None:
    """Catches silently accepted modes and missing runs represented as success."""
    assert client.post("/extractions/run", json={"mode": "invalid"}).status_code == 422
    assert client.get("/extractions/not-a-run").status_code == 404


def test_public_run_and_graph_payloads_strip_protected_trace_data(
    client: TestClient,
    repository,
) -> None:
    raw_sentinel = "raw-response-secret-sentinel"
    retry_sentinel = "retry-response-secret-sentinel"
    rejection_sentinel = "rejected-candidate-secret-sentinel"
    paper = PaperRecord(
        paper_id="protected-trace-paper",
        title="Protected trace",
        abstract="We study protected extraction traces.",
        source="test",
    )
    now = datetime.now(timezone.utc)
    extraction = ResearchExtraction(
        paper_id=paper.paper_id,
        run=ExtractionRun(
            run_id="protected-trace-run",
            mode=ExtractionMode.ONTOLOGY_LLM,
            model="provider-model",
            prompt_version="ontology-v1",
            ontology_version="academic-kg-v1",
            schema_version="research-extraction-v1",
            started_at=now,
            completed_at=now,
        ),
        rejected_assertions=[
            RejectedAssertion(
                paper_id=paper.paper_id,
                raw_item={"claim_text": rejection_sentinel},
                reason_code="evidence_not_supporting",
                reason_detail=f"unsafe detail {rejection_sentinel}",
                run_id="protected-trace-run",
            )
        ],
        raw_response=raw_sentinel,
        provider_metadata={
            "attempts": [{"raw_response": retry_sentinel}],
        },
    )
    repository.save_papers([paper])
    repository.upsert(paper, extraction)

    protected = repository.get_run("protected-trace-run")
    assert len(protected) == 1
    protected_json = protected[0].model_dump_json()
    assert raw_sentinel in protected_json
    assert retry_sentinel in protected_json
    assert rejection_sentinel in protected_json

    run_response = client.get("/extractions/protected-trace-run")
    graph_response = client.get("/graph")

    assert run_response.status_code == 200
    assert graph_response.status_code == 200
    for response in (run_response, graph_response):
        assert raw_sentinel not in response.text
        assert retry_sentinel not in response.text
        assert rejection_sentinel not in response.text

    public_run = run_response.json()[0]
    assert public_run["rejected_count"] == 1
    assert "raw_response" not in public_run
    assert "provider_metadata" not in public_run
    assert "rejected_assertions" not in public_run
    graph_run = next(
        node
        for node in graph_response.json()["nodes"]
        if node["label"] == "ExtractionRun"
    )
    assert set(graph_run["properties"]).isdisjoint(
        {
            "raw_response",
            "provider_metadata_json",
            "rejected_assertions_json",
        }
    )


def test_extraction_rejects_empty_batches(client: TestClient) -> None:
    """Catches completed run IDs that cannot subsequently be retrieved."""
    assert client.post("/extractions/run", json={"mode": "mock"}).status_code == 409
    assert client.post("/papers/import-sample").status_code == 201
    assert client.post(
        "/extractions/run",
        json={"mode": "mock", "paper_ids": []},
    ).status_code == 422


def test_unavailable_repository_returns_503() -> None:
    """Catches health checks that report success while storage is unavailable."""
    from academic_kg.api.app import create_app
    from academic_kg.graph.memory import MemoryGraphRepository

    class UnavailableRepository(MemoryGraphRepository):
        def health(self) -> bool:
            return False

    app = create_app(
        settings=Settings(_env_file=None, graph_backend="memory"),
        repository=UnavailableRepository(),
    )
    with TestClient(app) as test_client:
        response = test_client.get("/health")
    assert response.status_code == 503


def test_collection_validates_request_and_stores_results(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches unbounded/blank collection and results discarded before extraction."""
    from academic_kg.models import PaperRecord

    def fake_search(self, query: str, limit: int) -> list[PaperRecord]:
        assert query == "knowledge graph"
        assert limit == 2
        return [
            PaperRecord(
                paper_id="collected-1",
                title="Collected",
                abstract="We study knowledge graphs.",
                source="semantic_scholar",
            )
        ]

    monkeypatch.setattr(
        "academic_kg.collection.semantic_scholar.SemanticScholarCollector.search",
        fake_search,
    )
    assert client.post("/papers/collect", json={"query": "", "limit": 2}).status_code == 422
    assert client.post("/papers/collect", json={"query": "x", "limit": 101}).status_code == 422
    response = client.post(
        "/papers/collect",
        json={"query": "knowledge graph", "limit": 2},
    )
    assert response.status_code == 201
    assert response.json()[0]["paper_id"] == "collected-1"
    assert any(paper["paper_id"] == "collected-1" for paper in client.get("/papers").json())


def test_missing_llm_credential_returns_fixed_safe_503(repository) -> None:
    from academic_kg.api.app import create_app

    paper = PaperRecord(
        paper_id="real-mode-paper",
        title="Real mode",
        abstract="We study safe provider failures.",
        source="test",
    )
    repository.save_papers([paper])
    app = create_app(
        settings=Settings(
            _env_file=None,
            graph_backend="memory",
            llm_api_key=None,
        ),
        repository=repository,
    )

    with TestClient(app, raise_server_exceptions=False) as safe_client:
        response = safe_client.post(
            "/extractions/run",
            json={"mode": "ontology_llm"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "model service unavailable"}
    assert "LLM_API_KEY" not in response.text


@pytest.mark.parametrize("failure_kind", ["transport", "malformed"])
def test_model_provider_failures_return_fixed_safe_status(
    repository,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    from academic_kg.api.app import create_app
    from academic_kg.extraction.llm import (
        ChatCompletionClient,
        CompletionResult,
        CompletionUsage,
    )

    secret = f"{failure_kind}-provider-secret-must-not-leak"
    paper = PaperRecord(
        paper_id=f"{failure_kind}-paper",
        title="Provider failure",
        abstract="We study safe provider failures.",
        source="test",
    )
    repository.save_papers([paper])

    if failure_kind == "transport":

        def fail_complete(self, messages, response_schema):
            request = httpx.Request("POST", "https://provider.invalid")
            raise httpx.ConnectError(secret, request=request)

    else:

        def fail_complete(self, messages, response_schema):
            return CompletionResult(
                content=f"{{invalid {secret}",
                model="provider-model",
                usage=CompletionUsage(
                    prompt_tokens=1,
                    completion_tokens=1,
                ),
            )

    monkeypatch.setattr(ChatCompletionClient, "complete", fail_complete)
    app = create_app(
        settings=Settings(
            _env_file=None,
            graph_backend="memory",
            llm_api_key="test-key",
        ),
        repository=repository,
    )

    with TestClient(app, raise_server_exceptions=False) as safe_client:
        response = safe_client.post(
            "/extractions/run",
            json={"mode": "ontology_llm"},
        )

    expected_status = 503 if failure_kind == "transport" else 502
    expected_detail = (
        "model service unavailable"
        if failure_kind == "transport"
        else "model provider returned an invalid response"
    )
    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert secret not in response.text
    assert "test-key" not in response.text


def test_embedding_failures_at_extraction_boundary_return_fixed_safe_503(
    repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from academic_kg.api.app import create_app
    from academic_kg.extraction.embeddings import EmbeddingProviderError
    from academic_kg.extraction.pipeline import ExtractionPipeline

    secret = "embedding-provider-secret-must-not-leak"
    paper = PaperRecord(
        paper_id="embedding-failure-paper",
        title="Embedding failure",
        abstract="We study safe provider failures.",
        source="test",
    )
    repository.save_papers([paper])

    def fail_run(self, paper, extractor, run_id=None):
        raise EmbeddingProviderError(secret)

    monkeypatch.setattr(ExtractionPipeline, "run", fail_run)
    app = create_app(
        settings=Settings(_env_file=None, graph_backend="memory"),
        repository=repository,
    )

    with TestClient(app, raise_server_exceptions=False) as safe_client:
        response = safe_client.post(
            "/extractions/run",
            json={"mode": "mock"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "model service unavailable"}
    assert secret not in response.text


def test_missing_embedding_credential_returns_fixed_safe_503(
    repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from academic_kg.api.app import create_app
    from academic_kg.extraction.embeddings import (
        MissingEmbeddingCredentialError,
    )
    from academic_kg.extraction.pipeline import ExtractionPipeline

    secret = "missing-embedding-credential-secret-must-not-leak"
    paper = PaperRecord(
        paper_id="missing-embedding-paper",
        title="Missing embedding credential",
        abstract="We study safe provider failures.",
        source="test",
    )
    repository.save_papers([paper])

    def fail_run(self, paper, extractor, run_id=None):
        raise MissingEmbeddingCredentialError(secret)

    monkeypatch.setattr(ExtractionPipeline, "run", fail_run)
    app = create_app(
        settings=Settings(_env_file=None, graph_backend="memory"),
        repository=repository,
    )

    with TestClient(app, raise_server_exceptions=False) as safe_client:
        response = safe_client.post(
            "/extractions/run",
            json={"mode": "mock"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "model service unavailable"}
    assert secret not in response.text


def test_collection_transport_failure_returns_fixed_safe_503(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "collection-provider-secret-must-not-leak"

    def fail_search(self, query: str, limit: int):
        request = httpx.Request("GET", "https://collection.invalid")
        raise httpx.ConnectError(secret, request=request)

    monkeypatch.setattr(
        "academic_kg.collection.semantic_scholar.SemanticScholarCollector.search",
        fail_search,
    )

    response = client.post(
        "/papers/collect",
        json={"query": "knowledge graph", "limit": 2},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "collection service unavailable"}
    assert secret not in response.text


def test_evaluation_accepts_stored_run_ids(client: TestClient) -> None:
    """Catches evaluation that bypasses stored, traceable extraction batches."""
    assert client.post("/papers/import-sample").status_code == 201
    first = client.post(
        "/extractions/run",
        json={"mode": "mock", "paper_ids": ["sample-001"]},
    ).json()
    second = client.post(
        "/extractions/run",
        json={"mode": "mock", "paper_ids": ["sample-001"]},
    ).json()

    response = client.post(
        "/evaluation/run",
        json={
            "gold_run_id": first["run_id"],
            "predicted_run_id": second["run_id"],
        },
    )
    assert response.status_code == 200
    assert response.json()["entity_score"]["f1"] == 1.0


def test_evaluation_validation_failure_returns_fixed_safe_422(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "evaluation-api-secret-must-not-leak"
    assert client.post("/papers/import-sample").status_code == 201
    first = client.post(
        "/extractions/run",
        json={"mode": "mock", "paper_ids": ["sample-001"]},
    ).json()
    second = client.post(
        "/extractions/run",
        json={"mode": "mock", "paper_ids": ["sample-001"]},
    ).json()

    def fail_evaluation(gold, predicted):
        raise ValueError(secret)

    monkeypatch.setattr("academic_kg.api.app.evaluate", fail_evaluation)
    response = client.post(
        "/evaluation/run",
        json={
            "gold_run_id": first["run_id"],
            "predicted_run_id": second["run_id"],
        },
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "evaluation inputs are invalid"}
    assert secret not in response.text


def test_default_pipeline_construction_is_offline(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches accidental embedding or LLM traffic in the default mock workflow."""
    def fail_network(*args, **kwargs):
        raise AssertionError("offline sample workflow attempted network access")

    monkeypatch.setattr(
        "academic_kg.extraction.embeddings.OpenAIEmbeddingClient.embed",
        fail_network,
    )
    monkeypatch.setattr(
        "academic_kg.extraction.llm.ChatCompletionClient.complete",
        fail_network,
    )
    assert client.post("/papers/import-sample").status_code == 201
    assert client.post("/extractions/run", json={"mode": "mock"}).status_code == 200


def test_import_sample_does_not_depend_on_process_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
) -> None:
    """Catches sample-data lookup tied to whichever directory launched the API."""
    monkeypatch.chdir(tmp_path)
    assert client.post("/papers/import-sample").status_code == 201


def test_import_sample_uses_absolute_configured_data_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repository,
) -> None:
    """Catches installed-package lookup that ignores the container data override."""
    from academic_kg.api.app import create_app

    sample_path = tmp_path / "container-data" / "sample_abstracts.jsonl"
    sample_path.parent.mkdir()
    sample_path.write_text(
        PaperRecord(
            paper_id="configured-sample",
            title="Configured sample",
            abstract="We study configured sample paths.",
            source="test",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    unrelated_working_directory = tmp_path / "working-directory"
    unrelated_working_directory.mkdir()
    monkeypatch.chdir(unrelated_working_directory)
    app = create_app(
        settings=Settings(
            _env_file=None,
            graph_backend="memory",
            sample_data_path=sample_path,
        ),
        repository=repository,
    )

    with TestClient(app) as configured_client:
        response = configured_client.post("/papers/import-sample")

    assert response.status_code == 201
    assert [paper["paper_id"] for paper in response.json()] == [
        "configured-sample"
    ]


def test_sample_data_path_override_must_be_absolute() -> None:
    """Catches a container override whose meaning changes with process cwd."""
    with pytest.raises(ValidationError, match="sample_data_path"):
        Settings(
            _env_file=None,
            sample_data_path=Path("relative/sample_abstracts.jsonl"),
        )
