import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from academic_kg.collection.semantic_scholar import SemanticScholarCollector
from academic_kg.collection.sample import SamplePaperSource
from academic_kg.config import Settings


@pytest.fixture
def semantic_scholar_response() -> dict[str, object]:
    fixture_path = Path(__file__).parent / "fixtures" / "semantic_scholar_response.json"
    return json.loads(fixture_path.read_text(encoding="utf-8"))


@pytest.fixture
def mock_client(semantic_scholar_response: dict[str, object]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL(
            "https://api.semanticscholar.org/graph/v1/paper/search"
            "?query=knowledge+graph&limit=2"
            "&fields=paperId%2Ctitle%2Cabstract%2Cyear%2CexternalIds%2Curl"
        )
        assert "x-api-key" not in request.headers
        return httpx.Response(200, json=semantic_scholar_response)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    yield client
    client.close()


def test_semantic_scholar_maps_search_results(mock_client: httpx.Client) -> None:
    collector = SemanticScholarCollector(
        client=mock_client,
        settings=Settings(semantic_scholar_api_key=None),
    )

    papers = collector.search("knowledge graph", limit=2)

    assert [paper.paper_id for paper in papers] == ["S2-1", "S2-2"]
    assert papers[0].source == "semantic_scholar"
    assert papers[0].abstract == "We construct a scientific knowledge graph."
    assert papers[0].doi == "10.1000/s2-1"
    assert papers[0].source_url == "https://www.semanticscholar.org/paper/S2-1"


@pytest.mark.parametrize("limit", [0, 101])
def test_semantic_scholar_rejects_out_of_range_limit(limit: int) -> None:
    collector = SemanticScholarCollector(client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))))

    with pytest.raises(ValueError, match="limit must be between 1 and 100"):
        collector.search("knowledge graph", limit=limit)


def test_semantic_scholar_sends_configured_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "test-key"
        return httpx.Response(200, json={"data": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    collector = SemanticScholarCollector(
        client=client,
        settings=Settings(semantic_scholar_api_key="test-key"),
    )

    assert collector.search("knowledge graph", limit=1) == []
    client.close()


def test_sample_paper_source_loads_strict_jsonl_records(tmp_path: Path) -> None:
    input_path = tmp_path / "papers.jsonl"
    input_path.write_text(
        '{"paper_id":"p-1","title":"Example","abstract":"Abstract.","source":"sample"}\n',
        encoding="utf-8",
    )

    papers = SamplePaperSource().load(input_path)

    assert [(paper.paper_id, paper.source) for paper in papers] == [("p-1", "sample")]


def test_sample_paper_source_rejects_extra_json_fields(tmp_path: Path) -> None:
    input_path = tmp_path / "papers.jsonl"
    input_path.write_text(
        '{"paper_id":"p-1","title":"Example","abstract":"Abstract.","source":"sample","extra":"no"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        SamplePaperSource().load(input_path)
