import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from academic_kg.models import (
    Direction,
    EntityType,
    EvidenceSpan,
    ExtractionMode,
    ExtractionRun,
    Finding,
    PaperRecord,
    RejectedAssertion,
    ResearchEntity,
    ResearchExtraction,
)


def _paper(paper_id: str = "sample-001") -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        abstract=(
            "We study scientific relation extraction. "
            "Our method uses the SAMPLE dataset. "
            "It improves F1 by 4.2 points."
        ),
        source="test",
        year=2024,
    )


def _extraction(
    paper_id: str = "sample-001",
    *,
    run_id: str = "run-1",
    confidence: float = 0.9,
) -> ResearchExtraction:
    evidence = EvidenceSpan(
        sentence_text="It improves F1 by 4.2 points.",
        sentence_index=2,
        start_char=78,
        end_char=108,
    )
    run = ExtractionRun(
        run_id=run_id,
        mode=ExtractionMode.MOCK,
        model="deterministic-mock",
        prompt_version="mock-v1",
        ontology_version="1.0.0",
        schema_version="1.0.0",
        started_at=datetime(2026, 7, 30, tzinfo=timezone.utc),
        completed_at=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )

    def entity(entity_id: str, entity_type: EntityType, mention: str) -> ResearchEntity:
        return ResearchEntity(
            entity_id=entity_id,
            entity_type=entity_type,
            mention=mention,
            canonical_name=mention.casefold(),
            evidence=[evidence],
        )

    return ResearchExtraction(
        paper_id=paper_id,
        research_problems=[
            entity("p-1", EntityType.RESEARCH_PROBLEM, "relation extraction")
        ],
        methods=[entity("m-1", EntityType.METHOD, "our method")],
        datasets=[entity("d-1", EntityType.DATASET, "SAMPLE")],
        metrics=[entity("metric-1", EntityType.METRIC, "F1")],
        findings=[
            Finding(
                finding_id="f-1",
                claim_text=evidence.sentence_text,
                direction=Direction.INCREASE,
                value="4.2",
                unit="points",
                compared_with="m-1",
                metric_id="metric-1",
                evidence=[evidence],
                confidence=confidence,
            )
        ],
        run=run,
        rejected_assertions=[
            RejectedAssertion(
                paper_id=paper_id,
                raw_item={
                    "finding_id": "rejected-1",
                    "claim_text": "Unsupported claim",
                },
                reason_code="evidence_not_found",
                reason_detail="No exact sentence",
                run_id=run_id,
            )
        ],
        raw_response='{"untrusted": true}',
        provider_metadata={"attempt": 1},
    )


def test_projection_has_stable_evidence_backed_graph_without_rejected_edges() -> None:
    """Catches unstable IDs, lost evidence, and rejected semantic assertions."""
    from academic_kg.graph.projection import project_extraction

    paper = _paper()
    extraction = _extraction()

    graph = project_extraction(paper, extraction)
    repeated = project_extraction(paper, extraction)

    assert graph == repeated
    assert {node.label for node in graph.nodes} >= {
        "Paper",
        "ResearchProblem",
        "Method",
        "Dataset",
        "Metric",
        "Finding",
        "EvidenceSpan",
        "ExtractionRun",
    }
    edges = {(edge.source, edge.relation, edge.target) for edge in graph.edges}
    metric_node = next(node for node in graph.nodes if node.label == "Metric")
    method_node = next(node for node in graph.nodes if node.label == "Method")
    assert ("finding:f-1", "SUPPORTED_BY", "evidence:sample-001:2") in edges
    assert ("finding:f-1", "HAS_METRIC", metric_node.id) in edges
    assert ("finding:f-1", "COMPARES_WITH", method_node.id) in edges
    assert not {"MEASURED_BY", "COMPARED_WITH"} & {
        edge.relation for edge in graph.edges
    }
    assert all("rejected-1" not in endpoint for edge in graph.edges for endpoint in (edge.source, edge.target))

    run_node = next(node for node in graph.nodes if node.label == "ExtractionRun")
    assert run_node.properties["rejected_count"] == 1
    assert {
        "raw_response",
        "provider_metadata_json",
        "rejected_assertions_json",
    }.isdisjoint(run_node.properties)


def test_projection_scopes_generic_canonical_entities_per_paper() -> None:
    """Catches unrelated papers merging through bare generic entity names."""
    from academic_kg.graph.projection import project_extraction

    def method_node_id(paper_id: str, canonical_name: str) -> str:
        extraction = _extraction(paper_id)
        extraction.methods[0].canonical_name = canonical_name
        graph = project_extraction(_paper(paper_id), extraction)
        return next(node.id for node in graph.nodes if node.label == "Method")

    assert method_node_id("paper-a", "method") != method_node_id(
        "paper-b", "method"
    )
    assert method_node_id("paper-a", "method") == method_node_id(
        "paper-a", "method"
    )
    assert method_node_id("paper-a", "ontoextract") == method_node_id(
        "paper-b", "ontoextract"
    )


def test_memory_repository_contract_filters_and_returns_defensive_copies() -> None:
    """Catches duplicate upserts, ignored filters, unstable order, and mutable reads."""
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    paper_b = _paper("paper-b")
    paper_a = _paper("paper-a")
    extraction_b = _extraction("paper-b", run_id="batch-1", confidence=0.4)
    extraction_a = _extraction("paper-a", run_id="batch-1", confidence=0.9)

    repository.upsert(paper_b, extraction_b)
    repository.upsert(paper_a, extraction_a)
    first = repository.graph_slice(None, None, 0, 1000)
    repository.upsert(paper_a, extraction_a)
    repeated = repository.graph_slice(None, None, 0, 1000)

    assert len(first.nodes) == len(repeated.nodes)
    assert len(first.edges) == len(repeated.edges)
    assert {
        node.properties["paper_id"]
        for node in first.nodes
        if node.label == "Finding"
    } == {"paper-a", "paper-b"}
    assert [paper.paper_id for paper in repository.list_papers()] == [
        "paper-a",
        "paper-b",
    ]

    filtered = repository.graph_slice(
        ["paper-a"],
        [EntityType.METRIC],
        0.8,
        100,
    )
    assert {
        node.properties["paper_id"]
        for node in filtered.nodes
        if "paper_id" in node.properties
    } == {"paper-a"}
    assert "Method" not in {node.label for node in filtered.nodes}
    assert any(node.label == "Metric" for node in filtered.nodes)
    assert any(node.label == "Finding" for node in filtered.nodes)

    assert repository.graph_slice(["paper-b"], None, 0.8, 100).nodes
    assert not any(
        node.label == "Finding"
        for node in repository.graph_slice(["paper-b"], None, 0.8, 100).nodes
    )

    findings = repository.findings_for_paper("paper-a")
    assert findings[0].evidence[0].sentence_text == "It improves F1 by 4.2 points."
    findings[0].claim_text = "mutated"
    assert repository.findings_for_paper("paper-a")[0].claim_text != "mutated"

    run = repository.get_run("batch-1")
    assert [item.paper_id for item in run] == ["paper-a", "paper-b"]
    assert sum(len(item.findings) for item in run) == 2
    assert sum(len(item.rejected_assertions) for item in run) == 2

def test_repository_rejects_mismatched_paper_and_bounds_graph_limit() -> None:
    """Catches cross-paper provenance corruption and unbounded graph reads."""
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    with pytest.raises(ValueError, match="paper_id"):
        repository.upsert(_paper("paper-a"), _extraction("paper-b"))
    with pytest.raises(ValueError, match="1000"):
        repository.graph_slice(None, None, 0, 1001)


def test_memory_repository_keeps_one_paper_and_run_specific_assertions() -> None:
    """Catches Paper duplication and assertion provenance collapse across runs."""
    from academic_kg.graph.memory import MemoryGraphRepository
    from academic_kg.graph.projection import project_extraction

    paper = _paper()
    first = _extraction(run_id="run-1", confidence=0.4)
    second = _extraction(run_id="run-2", confidence=0.95)
    second.methods[0].mention = "revised method"
    second.methods[0].canonical_name = "revised method"
    second.findings[0].claim_text = "A revised finding."

    first_projection = project_extraction(paper, first)
    second_projection = project_extraction(paper, second)
    assert next(node.id for node in first_projection.nodes if node.label == "Finding") == "finding:f-1"
    assert next(node.id for node in second_projection.nodes if node.label == "Finding") == "finding:f-1"

    repository = MemoryGraphRepository()
    repository.save_papers([paper])
    repository.upsert(paper, first)
    repository.upsert(paper, second)
    graph = repository.graph_slice(None, None, 0, 1000)

    paper_nodes = [node for node in graph.nodes if node.label == "Paper"]
    assert [node.id for node in paper_nodes] == ["paper:sample-001"]
    finding_nodes = [node for node in graph.nodes if node.label == "Finding"]
    assert len(finding_nodes) == 2
    assert {node.properties["run_id"] for node in finding_nodes} == {
        "run-1",
        "run-2",
    }
    assert {node.properties["claim_text"] for node in finding_nodes} == {
        "It improves F1 by 4.2 points.",
        "A revised finding.",
    }
    method_nodes = [
        node
        for node in graph.nodes
        if node.label == "Method"
        and node.properties["canonical_name"] in {"our method", "revised method"}
    ]
    assert len(method_nodes) == 2
    assert {node.properties["canonical_name"] for node in method_nodes} == {
        "our method",
        "revised method",
    }
    assert len({node.id for node in finding_nodes + method_nodes}) == 4
    evidence_nodes = [
        node for node in graph.nodes if node.label == "EvidenceSpan"
    ]
    assert len(evidence_nodes) == 2
    assert {node.properties["run_id"] for node in evidence_nodes} == {
        "run-1",
        "run-2",
    }


def test_memory_repository_shares_canonical_entities_without_losing_provenance() -> None:
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    inputs = [
        ("paper-a", "run-a1", "local-a1", "Alias A"),
        ("paper-a", "run-a2", "local-a2", "Alias A revised"),
        ("paper-b", "run-b1", "local-b1", "Alias B"),
    ]
    for paper_id, run_id, local_id, mention in inputs:
        paper = _paper(paper_id)
        extraction = _extraction(paper_id, run_id=run_id)
        extraction.methods[0].entity_id = local_id
        extraction.methods[0].mention = mention
        extraction.methods[0].canonical_name = "shared canonical method"
        extraction.findings[0].compared_with = local_id
        repository.upsert(paper, extraction)

    graph = repository.graph_slice(None, None, 0, 1000)
    shared_methods = [
        node
        for node in graph.nodes
        if node.label == "Method"
        and node.properties["canonical_name"] == "shared canonical method"
    ]

    assert len(shared_methods) == 1
    shared = shared_methods[0]
    assert shared.properties == {
        "entity_type": "Method",
        "canonical_name": "shared canonical method",
    }
    assert {
        edge.source
        for edge in graph.edges
        if edge.relation == "USES_METHOD" and edge.target == shared.id
    } == {"paper:paper-a", "paper:paper-b"}
    assert len(
        {
            edge.source
            for edge in graph.edges
            if edge.relation == "ACCEPTED" and edge.target == shared.id
        }
    ) == 3
    assert len(
        {
            edge.target
            for edge in graph.edges
            if edge.source == shared.id and edge.relation == "SUPPORTED_BY"
        }
    ) == 3
    assert len(
        [
            edge
            for edge in graph.edges
            if edge.relation == "COMPARES_WITH" and edge.target == shared.id
        ]
    ) == 3

    paper_a_graph = repository.graph_slice(["paper-a"], None, 0, 1000)
    assert any(node.id == shared.id for node in paper_a_graph.nodes)
    assert not any(
        node.properties.get("paper_id") == "paper-b"
        for node in paper_a_graph.nodes
    )
    assert not any(
        edge.source == "paper:paper-b" or edge.target == "paper:paper-b"
        for edge in paper_a_graph.edges
    )

    protected_runs = [
        *repository.get_run("run-a1"),
        *repository.get_run("run-a2"),
        *repository.get_run("run-b1"),
    ]
    assert {run.methods[0].entity_id for run in protected_runs} == {
        "local-a1",
        "local-a2",
        "local-b1",
    }
    assert {run.methods[0].mention for run in protected_runs} == {
        "Alias A",
        "Alias A revised",
        "Alias B",
    }


def test_memory_upsert_stages_nothing_when_projection_fails() -> None:
    """Catches partial paper/extraction state surviving a failed projection."""
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    extraction = _extraction()
    extraction.findings[0].value = "1"

    with pytest.raises(ValueError, match="Decimal"):
        repository.upsert(_paper(), extraction)

    assert repository.list_papers() == []
    assert repository.get_run("run-1") == []
    assert repository.findings_for_paper("sample-001") == []
    empty_slice = repository.graph_slice(None, None, 0, 100)
    assert empty_slice.nodes == []
    assert empty_slice.edges == []


def test_memory_graph_uses_current_canonical_paper_metadata() -> None:
    """Catches historical run order overwriting refreshed Paper properties."""
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    old_paper = _paper()
    old_paper.title = "Old title"
    repository.upsert(old_paper, _extraction(run_id="run-z"))

    updated_paper = _paper()
    updated_paper.title = "Updated title"
    updated_paper.year = 2025
    repository.upsert(updated_paper, _extraction(run_id="run-a"))

    refreshed_paper = updated_paper.model_copy(
        update={"title": "Canonical title", "source_url": "https://example.test/paper"}
    )
    repository.save_papers([refreshed_paper])

    listed = repository.list_papers()[0].model_dump(mode="json")
    graph = repository.graph_slice(None, None, 0, 1000)
    graph_paper = next(node for node in graph.nodes if node.label == "Paper")
    assert graph_paper.properties == listed


def test_neo4j_upsert_uses_one_transaction_and_parameterised_values() -> None:
    """Catches data interpolation in Cypher and non-atomic per-paper writes."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    calls: list[tuple[str, dict[str, object]]] = []
    write_transactions = 0

    class Transaction:
        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

        def execute_write(self, callback, *args):
            nonlocal write_transactions
            write_transactions += 1
            return callback(Transaction(), *args)

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    paper = _paper()
    paper.title = "A title with ' quotes and $parameters"
    repository = Neo4jGraphRepository(Driver())
    repository.upsert(paper, _extraction())

    assert write_transactions == 1
    write_calls = calls[-20:]
    assert any("MERGE" in query for query, _ in write_calls)
    assert all(paper.title not in query for query, _ in write_calls)
    assert any(
        paper.title in repr(parameters)
        for _, parameters in write_calls
    )

    calls.clear()
    graph = repository.graph_slice(
        ["sample-001"],
        [EntityType.METHOD],
        0.7,
        10,
    )
    assert graph.nodes == []
    assert all("sample-001" not in query for query, _ in calls)
    assert any(
        parameters.get("paper_ids") == ["sample-001"]
        and parameters.get("limit") == 10
        and "LIMIT $limit" in query
        for query, parameters in calls
    )
    with pytest.raises(ValueError, match="1000"):
        repository.graph_slice(None, None, 0, 1001)


def test_neo4j_upsert_clears_stale_scoped_state_before_writing() -> None:
    """Catches replayed run/paper keys retaining superseded scoped assertions."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    calls: list[tuple[str, dict[str, object]]] = []

    class Transaction:
        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

        def execute_write(self, callback, *args):
            return callback(Transaction(), *args)

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    repository = Neo4jGraphRepository(Driver())
    calls.clear()
    repository.upsert(_paper(), _extraction())

    scope_deletes = [
        (index, parameters)
        for index, (query, parameters) in enumerate(calls)
        if "DETACH DELETE" in query
    ]
    accepted_deletes = [
        (index, parameters)
        for index, (query, parameters) in enumerate(calls)
        if "DELETE accepted" in query
    ]
    merge_indexes = [
        index for index, (query, _) in enumerate(calls) if "MERGE" in query
    ]
    assert len(scope_deletes) == 1
    assert len(accepted_deletes) == 1
    assert scope_deletes[0][1]["scope_prefix"] == "sample-001|run:run-1|"
    assert accepted_deletes[0][1]["run_node_id"] == "run:run-1:sample-001"
    assert merge_indexes
    assert scope_deletes[0][0] < merge_indexes[0]
    assert accepted_deletes[0][0] < merge_indexes[0]


def test_neo4j_paper_filter_reaches_shared_entities_via_paper_edges() -> None:
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    calls: list[tuple[str, dict[str, object]]] = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    repository = Neo4jGraphRepository(Driver())
    calls.clear()
    repository.graph_slice(["paper-a"], None, 0, 100)

    node_query, parameters = next(
        (query, parameters)
        for query, parameters in calls
        if "RETURN node.id AS id" in query
    )
    assert "EXISTS" in node_query
    assert "MATCH (paper:Paper)-[paper_relation]->(node)" in node_query
    assert parameters["paper_ids"] == ["paper-a"]
    assert set(parameters["paper_entity_relations"]) == {
        "INVESTIGATES",
        "USES_METHOD",
        "EVALUATED_ON",
        "USES_METRIC",
    }


def test_neo4j_graph_slice_hides_reconstruction_payloads() -> None:
    """Catches backend-only storage payloads leaking through the graph API."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            if "RETURN node.id AS id" in query:
                return [
                    {
                        "id": "paper-1|run:batch:paper-1",
                        "label": "ExtractionRun",
                        "properties": {
                            "id": "internal-storage-id",
                            "paper_id": "paper-1",
                            "run_id": "batch",
                            "mode": "mock",
                            "model": "deterministic-mock",
                            "prompt_version": "mock-v1",
                            "ontology_version": "1.0.0",
                            "schema_version": "1.0.0",
                            "started_at": "2026-07-30T00:00:00Z",
                            "completed_at": "2026-07-30T00:00:00Z",
                            "accepted_count": 1,
                            "rejected_count": 0,
                            "raw_response": '{"trace": true}',
                            "provider_metadata_json": '{"attempt": 1}',
                            "rejected_assertions_json": "[]",
                            "payload_json": '{"paper": "internal"}',
                            "extraction_json": '{"run": "internal"}',
                            "future_secret": "must-not-leak",
                        },
                    },
                    {
                        "id": "paper-1|run:batch|evidence:paper-1:2",
                        "label": "EvidenceSpan",
                        "properties": {
                            "paper_id": "paper-1",
                            "run_id": "batch",
                            "sentence_text": "Exact evidence.",
                            "sentence_index": 2,
                            "start_char": 10,
                            "end_char": 25,
                            "unexpected": "must-not-leak",
                        },
                    }
                ]
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    graph = Neo4jGraphRepository(Driver()).graph_slice(None, None, 0, 10)
    run_node = next(node for node in graph.nodes if node.label == "ExtractionRun")
    evidence_node = next(node for node in graph.nodes if node.label == "EvidenceSpan")
    assert {
        "raw_response",
        "provider_metadata_json",
        "rejected_assertions_json",
    }.isdisjoint(run_node.properties)
    assert "id" not in run_node.properties
    assert "future_secret" not in run_node.properties
    assert "payload_json" not in run_node.properties
    assert "extraction_json" not in run_node.properties
    assert evidence_node.properties == {
        "paper_id": "paper-1",
        "run_id": "batch",
        "sentence_text": "Exact evidence.",
        "sentence_index": 2,
        "start_char": 10,
        "end_char": 25,
    }


def test_neo4j_import_then_upsert_reuses_paper_identity_and_lists_once() -> None:
    """Catches imported and extracted versions of one paper becoming two nodes."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    stored_papers: dict[str, dict[str, object]] = {}

    class Transaction:
        def run(self, query: str, **parameters: object):
            if "MERGE (paper:Paper" in query:
                stored_papers[str(parameters["id"])] = dict(parameters["properties"])
            if "MERGE (stored:`Paper`" in query:
                for node in parameters["nodes"]:
                    stored_papers[str(node["id"])] = dict(node["properties"])
            return []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute_write(self, callback, *args):
            return callback(Transaction(), *args)

        def run(self, query: str, **parameters: object):
            if "paper.payload_json AS payload" in query:
                return [
                    {"id": paper_id, "payload": properties["payload_json"]}
                    for paper_id, properties in sorted(stored_papers.items())
                ]
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    repository = Neo4jGraphRepository(Driver())
    paper = _paper()
    repository.save_papers([paper])
    repository.upsert(paper, _extraction())

    assert list(stored_papers) == ["paper:sample-001"]
    assert [item.paper_id for item in repository.list_papers()] == ["sample-001"]


def test_neo4j_assertion_storage_ids_share_entities_but_scope_findings() -> None:
    """Catches shared entity identity losing run-specific finding provenance."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    calls: list[tuple[str, dict[str, object]]] = []

    class Transaction:
        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute_write(self, callback, *args):
            return callback(Transaction(), *args)

        def run(self, query: str, **parameters: object):
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    repository = Neo4jGraphRepository(Driver())
    first = _extraction(run_id="run-1")
    second = _extraction(run_id="run-2")
    second.methods[0].mention = "revised method"
    second.findings[0].claim_text = "A revised finding."
    repository.upsert(_paper(), first)
    repository.upsert(_paper(), second)

    def written_nodes(label: str) -> list[dict[str, object]]:
        return [
            node
            for query, parameters in calls
            if f"MERGE (stored:`{label}`" in query
            for node in parameters["nodes"]
        ]

    papers = written_nodes("Paper")
    assert {node["id"] for node in papers} == {"paper:sample-001"}
    findings = written_nodes("Finding")
    methods = written_nodes("Method")
    assert len({node["id"] for node in findings}) == 2
    assert len({node["id"] for node in methods}) == 1
    assert {
        tuple(sorted(node["properties"].items()))
        for node in methods
    } == {
        (
            ("canonical_name", "our method"),
            ("entity_type", "Method"),
        )
    }
    assert {node["properties"]["run_id"] for node in findings} == {
        "run-1",
        "run-2",
    }
    assert {node["properties"]["claim_text"] for node in findings} == {
        "It improves F1 by 4.2 points.",
        "A revised finding.",
    }


def test_neo4j_list_and_run_reads_are_bounded() -> None:
    """Catches full-database paper/run scans without an internal ceiling."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    calls: list[tuple[str, dict[str, object]]] = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    repository = Neo4jGraphRepository(Driver())
    calls.clear()
    assert repository.list_papers() == []
    assert repository.get_run("run-1") == []

    reads = [
            (query, parameters)
            for query, parameters in calls
            if "paper.payload_json AS payload" in query
            or "run.extraction_json AS payload" in query
    ]
    assert len(reads) == 2
    assert all("LIMIT $limit" in query for query, _ in reads)
    assert all(parameters["limit"] <= 1000 for _, parameters in reads)
    assert all("run-1" not in query for query, _ in reads)


def test_neo4j_list_and_run_reads_paginate_to_complete_results() -> None:
    """Catches bounded first-page reads silently truncating repository results."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    row_count = 1003
    paper_rows = [
        {
            "id": f"paper:paper-{index:04d}",
            "payload": _paper(f"paper-{index:04d}").model_dump_json(),
        }
        for index in range(row_count)
    ]
    run_rows = [
        {
            "id": f"run:batch:paper-{index:04d}",
            "payload": _extraction(
                f"paper-{index:04d}",
                run_id="batch",
            ).model_dump_json(),
        }
        for index in range(row_count)
    ]
    calls: list[tuple[str, dict[str, object]]] = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            if "RETURN paper." in query:
                rows = paper_rows
            elif "RETURN run." in query:
                rows = run_rows
            else:
                return []
            after_id = parameters.get("after_id")
            page = [
                row for row in rows
                if after_id is None or row["id"] > after_id
            ]
            return page[: int(parameters["limit"])]

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    repository = Neo4jGraphRepository(Driver())
    calls.clear()
    papers = repository.list_papers()
    run = repository.get_run("batch")

    assert len(papers) == row_count
    assert papers[0].paper_id == "paper-0000"
    assert papers[-1].paper_id == "paper-1002"
    assert len(run) == row_count
    assert run[0].paper_id == "paper-0000"
    assert run[-1].paper_id == "paper-1002"
    page_calls = [
        (query, parameters)
        for query, parameters in calls
        if "RETURN paper." in query or "RETURN run." in query
    ]
    assert len(page_calls) >= 4
    assert all("LIMIT $limit" in query for query, _ in page_calls)
    assert all(1 <= int(parameters["limit"]) <= 1000 for _, parameters in page_calls)
    assert all("$after_id" in query for query, _ in page_calls)


def test_neo4j_findings_use_chronological_latest_run_across_offsets() -> None:
    """Catches lexicographic timestamp ordering hiding the newest findings."""
    from academic_kg.graph.base import serialize_public_datetime
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    early = _extraction("sample-001", run_id="run-early")
    early.run.completed_at = datetime(
        2026, 7, 30, 8, tzinfo=timezone(timedelta(hours=8))
    )
    early.findings[0].finding_id = "f-early"
    late = _extraction("sample-001", run_id="run-late")
    late.run.completed_at = datetime(2026, 7, 30, 1, tzinfo=timezone.utc)
    late.findings[0].finding_id = "f-late"
    assert late.run.completed_at > early.run.completed_at
    assert (
        serialize_public_datetime(late.run.completed_at)
        < serialize_public_datetime(early.run.completed_at)
    )
    rows = sorted(
        (
            {
                "id": f"run:{extraction.run.run_id}:sample-001",
                "payload": extraction.model_dump_json(),
            }
            for extraction in (early, late)
        ),
        key=lambda row: row["id"],
    )

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            if "extraction_json AS payload" not in query:
                return []
            assert parameters["paper_id"] == "sample-001"
            after_id = parameters.get("after_id")
            page = [
                row for row in rows if after_id is None or row["id"] > after_id
            ]
            return page[: int(parameters["limit"])]

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    findings = Neo4jGraphRepository(Driver()).findings_for_paper("sample-001")

    assert [finding.finding_id for finding in findings] == ["f-late"]


def test_neo4j_graph_slice_rejects_unknown_labels_and_relations() -> None:
    """Catches dirty/shared database vocabulary leaking into public graph data."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    calls: list[tuple[str, dict[str, object]]] = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            calls.append((query, parameters))
            if "RETURN node.id AS id" in query:
                return [
                        {
                            "id": "paper:paper-1",
                            "label": "Paper",
                            "properties": {
                                "paper_id": "paper-1",
                                "title": "Safe",
                                "abstract": "Abstract.",
                                "source": "test",
                            },
                    },
                    {
                        "id": "metric:metric-1",
                        "label": "Metric",
                        "properties": {
                                "paper_id": "paper-1",
                                "entity_id": "metric-1",
                                "entity_type": "Metric",
                                "mention": "metric",
                                "canonical_name": "metric",
                                "run_id": "batch",
                            },
                    },
                    {
                        "id": "finding:finding-1",
                        "label": "Finding",
                        "properties": {
                            "paper_id": "paper-1",
                            "finding_id": "finding-1",
                            "claim_text": "Supported.",
                            "confidence": 0.9,
                            "run_id": "batch",
                        },
                    },
                    {
                        "id": "unknown:1",
                        "label": "Unknown",
                        "properties": {"paper_id": "paper-1"},
                    },
                ]
            if "RETURN source.id AS source" in query:
                return [
                    {
                        "source": "finding:finding-1",
                        "relation": "HAS_METRIC",
                        "target": "metric:metric-1",
                        "properties": {},
                    },
                    {
                        "source": "paper:paper-1",
                        "relation": "HAS_METRIC",
                        "target": "metric:metric-1",
                        "properties": {},
                    },
                    {
                        "source": "paper:paper-1",
                        "relation": "HACKS",
                        "target": "metric:metric-1",
                        "properties": {},
                    },
                    {
                        "source": "paper:paper-1",
                        "relation": "MEASURED_BY",
                        "target": "metric:metric-1",
                        "properties": {},
                    },
                    {
                        "source": "unknown:1",
                        "relation": "REPORTS",
                        "target": "metric:metric-1",
                        "properties": {},
                    },
                ]
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    graph = Neo4jGraphRepository(Driver()).graph_slice(None, None, 0, 100)

    assert {node.label for node in graph.nodes} == {"Paper", "Metric", "Finding"}
    assert [edge.relation for edge in graph.edges] == ["HAS_METRIC"]
    assert graph.edges[0].source == "finding:finding-1"
    node_query, node_parameters = next(
        (query, parameters)
        for query, parameters in calls
        if "RETURN node.id AS id" in query
    )
    edge_query, edge_parameters = next(
        (query, parameters)
        for query, parameters in calls
        if "RETURN source.id AS source" in query
    )
    assert "allowed_labels" in node_parameters
    assert "allowed_relations" in edge_parameters
    assert "$allowed_labels" in node_query
    assert "$allowed_relations" in edge_query
    assert {"HAS_METRIC", "COMPARES_WITH"} <= set(
        edge_parameters["allowed_relations"]
    )
    assert not {"MEASURED_BY", "COMPARED_WITH"} & set(
        edge_parameters["allowed_relations"]
    )


def test_projection_uses_every_approved_relation_signature() -> None:
    """Catches approved relation tokens attached to the wrong node labels."""
    from academic_kg.graph.projection import project_extraction

    graph = project_extraction(_paper(), _extraction())
    labels = {node.id: node.label for node in graph.nodes}
    signatures = {
        (edge.relation, labels[edge.source], labels[edge.target])
        for edge in graph.edges
    }

    assert signatures == {
        ("EXTRACTED", "ExtractionRun", "Paper"),
        ("ACCEPTED", "ExtractionRun", "ResearchProblem"),
        ("ACCEPTED", "ExtractionRun", "Method"),
        ("ACCEPTED", "ExtractionRun", "Dataset"),
        ("ACCEPTED", "ExtractionRun", "Metric"),
        ("ACCEPTED", "ExtractionRun", "Finding"),
        ("SUPPORTED_BY", "ResearchProblem", "EvidenceSpan"),
        ("SUPPORTED_BY", "Method", "EvidenceSpan"),
        ("SUPPORTED_BY", "Dataset", "EvidenceSpan"),
        ("SUPPORTED_BY", "Metric", "EvidenceSpan"),
        ("SUPPORTED_BY", "Finding", "EvidenceSpan"),
        ("INVESTIGATES", "Paper", "ResearchProblem"),
        ("USES_METHOD", "Paper", "Method"),
        ("EVALUATED_ON", "Paper", "Dataset"),
        ("USES_METRIC", "Paper", "Metric"),
        ("REPORTS", "Paper", "Finding"),
        ("HAS_METRIC", "Finding", "Metric"),
        ("COMPARES_WITH", "Finding", "Method"),
    }


def test_neo4j_materialization_matches_memory_property_shapes_with_nulls() -> None:
    """Catches omitted Neo4j nulls making public graph shapes backend-dependent."""
    from academic_kg.graph.memory import MemoryGraphRepository
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    paper = _paper()
    paper.year = None
    extraction = _extraction()
    extraction.findings[0].direction = None
    extraction.findings[0].value = None
    extraction.findings[0].unit = None
    extraction.findings[0].compared_with = None
    extraction.findings[0].metric_id = None
    extraction.raw_response = None

    memory = MemoryGraphRepository()
    memory.upsert(paper, extraction)
    expected = memory.graph_slice(None, None, 0, 1000)
    node_records = [
        {
            "id": node.id,
            "label": node.label,
            "properties": {
                **{
                    key: value
                    for key, value in node.properties.items()
                    if value is not None
                },
                "id": "internal-storage-property",
                "unexpected_secret": "must-not-leak",
            },
        }
        for node in expected.nodes
    ]
    edge_records = [
        {
            "source": edge.source,
            "relation": edge.relation,
            "target": edge.target,
            "properties": {"unexpected_secret": "must-not-leak"},
        }
        for edge in expected.edges
    ]

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            if "RETURN node.id AS id" in query:
                return node_records
            if "RETURN source.id AS source" in query:
                return edge_records
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    actual = Neo4jGraphRepository(Driver()).graph_slice(None, None, 0, 1000)
    assert actual == expected


def test_neo4j_rejects_every_label_missing_any_required_public_property() -> None:
    """Catches incomplete approved-label nodes and their incident edges leaking."""
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    contracts: dict[str, tuple[dict[str, object], set[str]]] = {
        "Paper": (
            {
                "paper_id": "paper-1",
                "title": "Paper",
                "abstract": "Abstract.",
                "source": "test",
            },
            {"doi", "year", "source_url"},
        ),
        "ResearchProblem": (
            {
                "entity_type": "ResearchProblem",
                "canonical_name": "problem",
            },
            set(),
        ),
        "Method": (
            {
                "entity_type": "Method",
                "canonical_name": "method",
            },
            set(),
        ),
        "Dataset": (
            {
                "entity_type": "Dataset",
                "canonical_name": "dataset",
            },
            set(),
        ),
        "Metric": (
            {
                "entity_type": "Metric",
                "canonical_name": "metric",
            },
            set(),
        ),
        "Finding": (
            {
                "paper_id": "paper-1",
                "finding_id": "finding-1",
                "claim_text": "Finding.",
                "confidence": 0.9,
                "run_id": "batch",
            },
            {"direction", "value", "unit", "compared_with", "metric_id"},
        ),
        "EvidenceSpan": (
            {
                "paper_id": "paper-1",
                "run_id": "batch",
                "sentence_text": "Evidence.",
                "sentence_index": 0,
                "start_char": 0,
                "end_char": 9,
            },
            set(),
        ),
        "ExtractionRun": (
            {
                "paper_id": "paper-1",
                "run_id": "batch",
                "mode": "mock",
                "model": "deterministic-mock",
                "prompt_version": "mock-v1",
                "ontology_version": "1.0.0",
                "schema_version": "1.0.0",
                "started_at": "2026-07-30T00:00:00Z",
                "completed_at": "2026-07-30T00:00:00Z",
                "accepted_count": 1,
                "rejected_count": 0,
            },
            set(),
        ),
    }
    valid_nodes = [
        {
            "id": f"valid:{label}",
            "label": label,
            "properties": {
                **required,
                "id": "internal",
                "unexpected_secret": "must-not-leak",
            },
        }
        for label, (required, _) in contracts.items()
    ]
    dirty_nodes: list[dict[str, object]] = []
    dirty_edges: list[dict[str, object]] = []
    incident_signature = {
        "Paper": ("INVESTIGATES", True, "ResearchProblem"),
        "ResearchProblem": ("INVESTIGATES", False, "Paper"),
        "Method": ("USES_METHOD", False, "Paper"),
        "Dataset": ("EVALUATED_ON", False, "Paper"),
        "Metric": ("USES_METRIC", False, "Paper"),
        "Finding": ("REPORTS", False, "Paper"),
        "EvidenceSpan": ("SUPPORTED_BY", False, "Finding"),
        "ExtractionRun": ("EXTRACTED", True, "Paper"),
    }
    for label, (required, _) in contracts.items():
        relation, dirty_is_source, other_label = incident_signature[label]
        for missing_key in required:
            node_id = f"dirty:{label}:{missing_key}"
            dirty_nodes.append(
                {
                    "id": node_id,
                    "label": label,
                    "properties": {
                        key: value
                        for key, value in required.items()
                        if key != missing_key
                    },
                }
            )
            dirty_edges.append(
                {
                    "source": node_id if dirty_is_source else f"valid:{other_label}",
                    "relation": relation,
                    "target": f"valid:{other_label}" if dirty_is_source else node_id,
                    "properties": {},
                }
            )

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            if "RETURN node.id AS id" in query:
                return [*valid_nodes, *dirty_nodes]
            if "RETURN source.id AS source" in query:
                return dirty_edges
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    graph = Neo4jGraphRepository(Driver()).graph_slice(None, None, 0, 1000)
    assert {node.id for node in graph.nodes} == {
        f"valid:{label}" for label in contracts
    }
    assert graph.edges == []
    by_label = {node.label: node for node in graph.nodes}
    assert set(by_label) == set(contracts)
    for label, (required, optional) in contracts.items():
        properties = by_label[label].properties
        assert set(properties) == {*required, *optional}
        assert all(properties[key] is None for key in optional)
        assert "id" not in properties
        assert "unexpected_secret" not in properties


def _neo4j_graph_from_public_records(
    node_records: list[dict[str, object]],
    edge_records: list[dict[str, object]],
):
    from academic_kg.graph.neo4j import Neo4jGraphRepository

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **parameters: object):
            if "RETURN node.id AS id" in query:
                return node_records
            if "RETURN source.id AS source" in query:
                return edge_records
            return []

    class Driver:
        def session(self):
            return Session()

        def verify_connectivity(self):
            return None

        def close(self):
            return None

    return Neo4jGraphRepository(Driver()).graph_slice(None, None, 0, 1000)


def _representative_public_graph():
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    repository.upsert(_paper(), _extraction())
    return repository.graph_slice(None, None, 0, 1000)


def _dirty_public_record_graph(
    label: str,
    changes: dict[str, object],
):
    expected = _representative_public_graph()
    dirty_node_id = ""
    node_records: list[dict[str, object]] = []
    for node in expected.nodes:
        properties = {
            key: value
            for key, value in node.properties.items()
            if value is not None
        }
        if node.label == label:
            dirty_node_id = node.id
            properties.update(changes)
        node_records.append(
            {
                "id": node.id,
                "label": node.label,
                "properties": properties,
            }
        )
    assert dirty_node_id
    edge_records = [
        {
            "source": edge.source,
            "relation": edge.relation,
            "target": edge.target,
            "properties": dict(edge.properties),
        }
        for edge in expected.edges
    ]
    return (
        _neo4j_graph_from_public_records(node_records, edge_records),
        dirty_node_id,
    )


@pytest.mark.parametrize(
    ("label", "changes"),
    [
        ("Paper", {"title": ["Paper"]}),
        ("ResearchProblem", {"canonical_name": {"text": "problem"}}),
        ("Method", {"canonical_name": ["method"]}),
        ("Dataset", {"canonical_name": {"value": "dataset"}}),
        ("Metric", {"canonical_name": 7}),
        ("Finding", {"claim_text": ["Finding."]}),
        ("EvidenceSpan", {"sentence_text": {"text": "Evidence."}}),
        ("ExtractionRun", {"model": ["deterministic-mock"]}),
    ],
    ids=[
        "paper",
        "research-problem",
        "method",
        "dataset",
        "metric",
        "finding",
        "evidence",
        "extraction-run",
    ],
)
def test_neo4j_rejects_wrong_property_types_for_every_public_label(
    label: str,
    changes: dict[str, object],
) -> None:
    """Catches approved keys with primitive/container types projection cannot emit."""
    graph, dirty_node_id = _dirty_public_record_graph(label, changes)

    assert dirty_node_id not in {node.id for node in graph.nodes}
    assert all(
        edge.source != dirty_node_id and edge.target != dirty_node_id
        for edge in graph.edges
    )


@pytest.mark.parametrize(
    ("label", "wrong_entity_type"),
    [
        ("ResearchProblem", "Method"),
        ("Method", "Dataset"),
        ("Dataset", "Metric"),
        ("Metric", "Method"),
    ],
)
def test_neo4j_rejects_entity_type_that_does_not_match_node_label(
    label: str,
    wrong_entity_type: str,
) -> None:
    """Catches ontology entity values disagreeing with their public node label."""
    graph, dirty_node_id = _dirty_public_record_graph(
        label,
        {"entity_type": wrong_entity_type},
    )

    assert dirty_node_id not in {node.id for node in graph.nodes}
    assert all(
        edge.source != dirty_node_id and edge.target != dirty_node_id
        for edge in graph.edges
    )


@pytest.mark.parametrize(
    ("label", "changes"),
    [
        ("Paper", {"year": "2024"}),
        ("Paper", {"year": True}),
        ("Paper", {"title": object()}),
        ("Finding", {"confidence": 1}),
        ("Finding", {"confidence": "0.9"}),
        ("Finding", {"confidence": 1.01}),
        ("Finding", {"confidence": float("nan")}),
        ("Finding", {"confidence": float("inf")}),
        ("Finding", {"direction": "sideways"}),
        ("Finding", {"value": 4.2}),
        ("Finding", {"value": "NaN"}),
        ("Finding", {"value": "Infinity"}),
        ("EvidenceSpan", {"sentence_index": "0"}),
        ("EvidenceSpan", {"sentence_index": True}),
        ("EvidenceSpan", {"start_char": -1}),
        ("EvidenceSpan", {"end_char": 78}),
        ("ExtractionRun", {"mode": "invalid"}),
        ("ExtractionRun", {"accepted_count": 1.5}),
        ("ExtractionRun", {"accepted_count": True}),
        ("ExtractionRun", {"accepted_count": "1"}),
        ("ExtractionRun", {"rejected_count": -1}),
        ("ExtractionRun", {"started_at": "not-a-timestamp"}),
    ],
    ids=[
        "numeric-string-year",
        "bool-year",
        "non-json-property",
        "integer-confidence",
        "numeric-string-confidence",
        "confidence-above-one",
        "nan-confidence",
        "infinite-confidence",
        "invalid-direction",
        "numeric-decimal-value",
        "nan-decimal-value",
        "infinite-decimal-value",
        "string-sentence-index",
        "bool-sentence-index",
        "negative-start-offset",
        "end-not-after-start",
        "invalid-extraction-mode",
        "non-integer-accepted-count",
        "bool-accepted-count",
        "string-accepted-count",
        "negative-rejected-count",
        "invalid-timestamp",
    ],
)
def test_neo4j_rejects_public_property_domain_violations(
    label: str,
    changes: dict[str, object],
) -> None:
    """Catches well-keyed Neo4j records outside the projection value contract."""
    graph, dirty_node_id = _dirty_public_record_graph(label, changes)

    assert dirty_node_id not in {node.id for node in graph.nodes}
    assert all(
        edge.source != dirty_node_id and edge.target != dirty_node_id
        for edge in graph.edges
    )


def test_projection_rejects_invalid_public_properties_without_coercing() -> None:
    """Catches projection silently emitting types outside its public contract."""
    from academic_kg.graph.projection import project_extraction

    extraction = _extraction()
    extraction.findings[0].confidence = 1

    with pytest.raises(ValueError, match="invalid Finding public properties"):
        project_extraction(_paper(), extraction)


def test_memory_repository_rejects_invalid_stored_public_properties() -> None:
    """Catches memory corruption bypassing the shared public validator."""
    from academic_kg.graph.memory import MemoryGraphRepository

    repository = MemoryGraphRepository()
    repository.upsert(_paper(), _extraction())
    stored_graph = repository._graphs[("run-1", "sample-001")]
    finding = next(node for node in stored_graph.nodes if node.label == "Finding")
    finding.properties["confidence"] = 1

    with pytest.raises(
        ValueError,
        match="memory repository contains invalid Finding public properties",
    ):
        repository.graph_slice(None, None, 0, 1000)


@pytest.mark.parametrize(
    "value",
    [
        "01",
        "+1",
        " 1",
        "1 ",
        "1e2",
        "1E2",
        "0E+0",
    ],
)
def test_neo4j_rejects_parseable_but_noncanonical_finding_values(
    value: str,
) -> None:
    """Catches numeric aliases that the Decimal-based producer cannot emit."""
    graph, dirty_node_id = _dirty_public_record_graph(
        "Finding",
        {"value": value},
    )

    assert dirty_node_id not in {node.id for node in graph.nodes}
    assert all(
        edge.source != dirty_node_id and edge.target != dirty_node_id
        for edge in graph.edges
    )


@pytest.mark.parametrize(
    ("domain_value", "projected_value"),
    [
        ("01", "1"),
        ("0", "0"),
        ("-0", "-0"),
        ("0.0", "0.0"),
        ("-0.0", "-0.0"),
        ("1e2", "1E+2"),
        ("1.2300", "1.2300"),
    ],
)
def test_projection_and_neo4j_accept_exact_decimal_producer_spellings(
    domain_value: str,
    projected_value: str,
) -> None:
    """Catches validator drift from Decimal's exact projection spelling."""
    from academic_kg.graph.projection import project_extraction

    extraction = _extraction()
    extraction.findings[0].value = Decimal(domain_value)
    projected = project_extraction(_paper(), extraction)
    finding = next(node for node in projected.nodes if node.label == "Finding")
    assert finding.properties["value"] == projected_value

    graph, finding_id = _dirty_public_record_graph(
        "Finding",
        {"value": projected_value},
    )
    assert finding_id in {node.id for node in graph.nodes}


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-07-30T00",
        "2026-07-30T00:00:00+00:00",
        "2026-07-30T00:00:00.000000Z",
        "2026-07-30T00:00:00.123Z",
    ],
)
def test_neo4j_rejects_parseable_but_noncanonical_run_timestamps(
    timestamp: str,
) -> None:
    """Catches datetime aliases that the shared canonical producer cannot emit."""
    graph, dirty_node_id = _dirty_public_record_graph(
        "ExtractionRun",
        {"started_at": timestamp},
    )

    assert dirty_node_id not in {node.id for node in graph.nodes}
    assert all(
        edge.source != dirty_node_id and edge.target != dirty_node_id
        for edge in graph.edges
    )


def _rejection_trace_with_raw_item(raw_item_json: str) -> str:
    return (
        '[{"paper_id": "sample-001", "raw_item": '
        f'{raw_item_json}, "reason_code": "evidence_not_found", '
        '"reason_detail": "No exact sentence", "run_id": "run-1"}]'
    )


@pytest.mark.parametrize(
    ("field", "trace"),
    [
        ("provider_metadata_json", '{"attempt": 1, "attempt": 2}'),
        (
            "provider_metadata_json",
            '{"nested": {"attempt": 1, "attempt": 2}}',
        ),
        (
            "rejected_assertions_json",
            (
                '[{"paper_id": "sample-001", "paper_id": "paper-2", '
                '"raw_item": {}, "reason_code": "evidence_not_found", '
                '"reason_detail": "No exact sentence", "run_id": "run-1"}]'
            ),
        ),
        (
            "rejected_assertions_json",
            _rejection_trace_with_raw_item('{"claim": 1, "claim": 2}'),
        ),
    ],
    ids=[
        "provider-top-level-duplicate",
        "provider-nested-duplicate",
        "rejection-element-duplicate",
        "rejection-raw-item-duplicate",
    ],
)
def test_neo4j_ignores_nonpublic_trace_json_with_duplicate_keys(
    field: str,
    trace: str,
) -> None:
    """Catches protected trace fields being parsed or exposed by public reads."""
    graph, dirty_node_id = _dirty_public_record_graph(
        "ExtractionRun",
        {field: trace},
    )

    run = next(node for node in graph.nodes if node.id == dirty_node_id)
    assert field not in run.properties


def _nested_list(depth: int) -> object:
    value: object = 0
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    ("field", "under_limit_trace", "over_limit_trace"),
    [
        (
            "provider_metadata_json",
            json.dumps({"nested": _nested_list(63)}, sort_keys=True),
            json.dumps({"nested": _nested_list(64)}, sort_keys=True),
        ),
        (
            "rejected_assertions_json",
            json.dumps(
                [
                    {
                        "paper_id": "sample-001",
                        "raw_item": {"nested": _nested_list(61)},
                        "reason_code": "evidence_not_found",
                        "reason_detail": "No exact sentence",
                        "run_id": "run-1",
                    }
                ],
                sort_keys=True,
            ),
            json.dumps(
                [
                    {
                        "paper_id": "sample-001",
                        "raw_item": {"nested": _nested_list(62)},
                        "reason_code": "evidence_not_found",
                        "reason_detail": "No exact sentence",
                        "run_id": "run-1",
                    }
                ],
                sort_keys=True,
            ),
        ),
    ],
    ids=["provider-depth-bound", "rejection-depth-bound"],
)
def test_neo4j_public_reads_ignore_trace_depth(
    field: str,
    under_limit_trace: str,
    over_limit_trace: str,
) -> None:
    """Catches graph reads allocating or validating protected trace JSON."""
    under_graph, under_node_id = _dirty_public_record_graph(
        "ExtractionRun",
        {field: under_limit_trace},
    )
    over_graph, over_node_id = _dirty_public_record_graph(
        "ExtractionRun",
        {field: over_limit_trace},
    )

    under_run = next(node for node in under_graph.nodes if node.id == under_node_id)
    over_run = next(node for node in over_graph.nodes if node.id == over_node_id)
    assert field not in under_run.properties
    assert field not in over_run.properties


@pytest.mark.parametrize(
    ("field", "trace"),
    [
        (
            "provider_metadata_json",
            '{"nested": ' + ("[" * 1200) + "0" + ("]" * 1200) + "}",
        ),
        (
            "rejected_assertions_json",
            _rejection_trace_with_raw_item(
                '{"nested": ' + ("[" * 1200) + "0" + ("]" * 1200) + "}"
            ),
        ),
    ],
    ids=["provider-deep-recursion", "rejection-deep-recursion"],
)
def test_neo4j_safely_ignores_extremely_deep_nonpublic_trace_json(
    field: str,
    trace: str,
) -> None:
    """Catches dirty protected trace data crashing or entering graph reads."""
    graph, dirty_node_id = _dirty_public_record_graph(
        "ExtractionRun",
        {field: trace},
    )

    run = next(node for node in graph.nodes if node.id == dirty_node_id)
    assert field not in run.properties


@pytest.mark.parametrize("rejected_count", [0, 2])
def test_neo4j_public_rejected_count_is_independent_of_protected_trace(
    rejected_count: int,
) -> None:
    """Catches public graph reads depending on unavailable protected trace data."""
    graph, dirty_node_id = _dirty_public_record_graph(
        "ExtractionRun",
        {"rejected_count": rejected_count},
    )

    run = next(node for node in graph.nodes if node.id == dirty_node_id)
    assert run.properties["rejected_count"] == rejected_count


def test_projection_canonical_strings_round_trip_unchanged_across_backends() -> None:
    """Catches producer/validator drift for public decimal and timestamp strings."""
    from academic_kg.graph.memory import MemoryGraphRepository
    from academic_kg.graph.projection import project_extraction

    paper = _paper()
    extraction = _extraction()
    extraction.findings[0] = Finding(
        finding_id="f-1",
        claim_text="It improves F1 by 4.2 points.",
        direction=Direction.INCREASE,
        value=Decimal("1E+2"),
        unit="points",
        compared_with="m-1",
        metric_id="metric-1",
        evidence=extraction.findings[0].evidence,
        confidence=0.9,
    )
    extraction.run = ExtractionRun(
        run_id="run-1",
        mode=ExtractionMode.MOCK,
        model="deterministic-mock",
        prompt_version="mock-v1",
        ontology_version="1.0.0",
        schema_version="1.0.0",
        started_at=datetime(
            2026,
            7,
            30,
            0,
            0,
            0,
            123000,
            tzinfo=timezone.utc,
        ),
        completed_at=datetime(
            2026,
            7,
            30,
            8,
            0,
            tzinfo=timezone(timedelta(hours=8)),
        ),
    )
    extraction.provider_metadata = {
        "z": ["é", {"b": 2, "a": 1}],
        "a": True,
    }
    extraction.rejected_assertions[0].raw_item = {
        "z": "é",
        "a": {"b": 2, "a": 1},
    }

    projected = project_extraction(paper, extraction)
    finding = next(node for node in projected.nodes if node.label == "Finding")
    run = next(node for node in projected.nodes if node.label == "ExtractionRun")
    assert finding.properties["value"] == "1E+2"
    assert run.properties["started_at"] == "2026-07-30T00:00:00.123000Z"
    assert run.properties["completed_at"] == "2026-07-30T08:00:00+08:00"
    assert {
        "provider_metadata_json",
        "rejected_assertions_json",
        "raw_response",
    }.isdisjoint(run.properties)

    memory = MemoryGraphRepository()
    memory.upsert(paper, extraction)
    protected = memory.get_run("run-1")[0]
    assert protected.provider_metadata == extraction.provider_metadata
    assert (
        protected.rejected_assertions[0].raw_item
        == extraction.rejected_assertions[0].raw_item
    )
    expected = memory.graph_slice(None, None, 0, 1000)
    node_records = [
        {
            "id": node.id,
            "label": node.label,
            "properties": {
                key: value
                for key, value in node.properties.items()
                if value is not None
            },
        }
        for node in expected.nodes
    ]
    edge_records = [
        {
            "source": edge.source,
            "relation": edge.relation,
            "target": edge.target,
            "properties": dict(edge.properties),
        }
        for edge in expected.edges
    ]

    assert _neo4j_graph_from_public_records(node_records, edge_records) == expected


@pytest.mark.parametrize(
    ("offset", "expected_suffix"),
    [
        (timedelta(seconds=30), "+00:00:30"),
        (timedelta(microseconds=1), "+00:00:00.000001"),
    ],
)
def test_projection_preserves_subminute_timezone_offsets_canonically(
    offset: timedelta,
    expected_suffix: str,
) -> None:
    """Catches canonical timestamp serialization losing valid UTC offset seconds."""
    from academic_kg.graph.projection import project_extraction

    extraction = _extraction()
    zone = timezone(offset)
    extraction.run = extraction.run.model_copy(
        update={
            "started_at": datetime(2026, 7, 30, tzinfo=zone),
            "completed_at": datetime(2026, 7, 30, tzinfo=zone),
        }
    )

    graph = project_extraction(_paper(), extraction)
    run = next(node for node in graph.nodes if node.label == "ExtractionRun")
    assert run.properties["started_at"] == f"2026-07-30T00:00:00{expected_suffix}"
    assert run.properties["completed_at"] == (
        f"2026-07-30T00:00:00{expected_suffix}"
    )


def test_projection_accepts_datetime_subclass_preserved_by_domain_model() -> None:
    """Catches producer guards rejecting values valid for the datetime domain type."""
    from academic_kg.graph.projection import project_extraction

    class DomainDatetime(datetime):
        pass

    extraction = _extraction()
    value = DomainDatetime(2026, 7, 30, tzinfo=timezone.utc)
    extraction.run = extraction.run.model_copy(
        update={"started_at": value, "completed_at": value}
    )

    graph = project_extraction(_paper(), extraction)
    run = next(node for node in graph.nodes if node.label == "ExtractionRun")
    assert run.properties["started_at"] == "2026-07-30T00:00:00Z"
    assert run.properties["completed_at"] == "2026-07-30T00:00:00Z"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("finding-value", "Decimal"),
        ("run-timestamp", "datetime"),
    ],
)
def test_projection_fails_fast_on_mutated_non_domain_values(
    mutation: str,
    message: str,
) -> None:
    """Catches projection silently coercing corrupted typed-domain state."""
    from academic_kg.graph.projection import project_extraction

    extraction = _extraction()
    if mutation == "finding-value":
        extraction.findings[0].value = "1"
    else:
        extraction.run.started_at = "2026-07-30T00:00:00Z"

    with pytest.raises(ValueError, match=message):
        project_extraction(_paper(), extraction)


def test_projection_does_not_materialize_protected_trace_values() -> None:
    """Catches public projection touching or exposing protected trace state."""
    from academic_kg.graph.projection import project_extraction

    extraction = _extraction()
    extraction.provider_metadata = {"bad": object()}
    extraction.rejected_assertions[0].raw_item = {"bad": object()}

    graph = project_extraction(_paper(), extraction)
    run = next(node for node in graph.nodes if node.label == "ExtractionRun")

    assert {
        "provider_metadata_json",
        "rejected_assertions_json",
        "raw_response",
    }.isdisjoint(run.properties)
