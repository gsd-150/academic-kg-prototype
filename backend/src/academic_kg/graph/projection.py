import hashlib
import json
from decimal import Decimal

from academic_kg.graph.base import (
    GraphEdge,
    GraphNode,
    GraphSlice,
    materialize_public_node_properties,
    serialize_public_datetime,
    serialize_public_decimal,
)
from academic_kg.models import (
    EntityType,
    EvidenceSpan,
    Finding,
    JsonValue,
    PaperRecord,
    ResearchEntity,
    ResearchExtraction,
)


_PAPER_RELATION = {
    EntityType.RESEARCH_PROBLEM: "INVESTIGATES",
    EntityType.METHOD: "USES_METHOD",
    EntityType.DATASET: "EVALUATED_ON",
    EntityType.METRIC: "USES_METRIC",
}
# Bare generic heads name a role, not a specific artifact; merging them across
# papers would assert that unrelated works share one method or dataset.
GENERIC_CANONICAL_NAMES = frozenset(
    {
        "algorithm",
        "approach",
        "architecture",
        "baseline",
        "benchmark",
        "corpus",
        "data",
        "dataset",
        "evaluation",
        "experiment",
        "framework",
        "measure",
        "method",
        "methodology",
        "metric",
        "model",
        "pipeline",
        "problem",
        "score",
        "system",
        "task",
        "technique",
    }
)


def _evidence_id(paper_id: str, evidence: EvidenceSpan) -> str:
    return f"evidence:{paper_id}:{evidence.sentence_index}"


def _entity_id(paper_id: str, entity: ResearchEntity) -> str:
    identity_parts = [entity.entity_type.value, entity.canonical_name]
    if entity.canonical_name in GENERIC_CANONICAL_NAMES:
        identity_parts.append(paper_id)
    identity = json.dumps(
        identity_parts,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()
    return f"entity:{entity.entity_type.value.casefold()}:{digest}"


def _finding_properties(
    paper_id: str,
    finding: Finding,
    run_id: str,
) -> dict[str, JsonValue]:
    if finding.value is not None and not isinstance(finding.value, Decimal):
        raise ValueError("finding value must be a Decimal or None")
    return {
        "paper_id": paper_id,
        "finding_id": finding.finding_id,
        "claim_text": finding.claim_text,
        "direction": finding.direction.value if finding.direction is not None else None,
        "value": (
            serialize_public_decimal(finding.value)
            if isinstance(finding.value, Decimal)
            else finding.value
        ),
        "unit": finding.unit,
        "compared_with": finding.compared_with,
        "metric_id": finding.metric_id,
        "confidence": finding.confidence,
        "run_id": run_id,
    }


def project_extraction(
    paper: PaperRecord,
    extraction: ResearchExtraction,
) -> GraphSlice:
    """Project one validated extraction into stable, evidence-backed graph records."""
    if paper.paper_id != extraction.paper_id:
        raise ValueError("paper_id must match extraction.paper_id")

    run_id = extraction.run.run_id
    nodes: dict[str, GraphNode] = {}
    edges: dict[tuple[str, str, str], GraphEdge] = {}

    def add_node(node: GraphNode) -> None:
        properties = materialize_public_node_properties(
            node.label,
            dict(node.properties),
        )
        if properties is None:
            raise ValueError(
                f"projection emitted invalid {node.label} public properties"
            )
        nodes[node.id] = node.model_copy(
            deep=True,
            update={"properties": properties},
        )

    def add_edge(source: str, relation: str, target: str) -> None:
        key = (source, relation, target)
        edges[key] = GraphEdge(source=source, relation=relation, target=target)

    def add_evidence(evidence: EvidenceSpan) -> str:
        node_id = _evidence_id(paper.paper_id, evidence)
        add_node(
            GraphNode(
                id=node_id,
                label="EvidenceSpan",
                properties={
                    "paper_id": paper.paper_id,
                    "run_id": run_id,
                    **evidence.model_dump(mode="json"),
                },
            )
        )
        return node_id

    paper_node_id = f"paper:{paper.paper_id}"
    add_node(
        GraphNode(
            id=paper_node_id,
            label="Paper",
            properties=paper.model_dump(mode="json"),
        )
    )

    run_node_id = f"run:{run_id}:{paper.paper_id}"
    started_at = serialize_public_datetime(extraction.run.started_at)
    completed_at = serialize_public_datetime(extraction.run.completed_at)
    run_properties = extraction.run.model_dump(
        mode="json",
        exclude={"started_at", "completed_at"},
    )
    add_node(
        GraphNode(
            id=run_node_id,
            label="ExtractionRun",
            properties={
                "paper_id": paper.paper_id,
                **run_properties,
                "started_at": started_at,
                "completed_at": completed_at,
                "accepted_count": sum(
                    len(items)
                    for items in (
                        extraction.research_problems,
                        extraction.methods,
                        extraction.datasets,
                        extraction.metrics,
                        extraction.findings,
                    )
                ),
                "rejected_count": len(extraction.rejected_assertions),
            },
        )
    )
    add_edge(run_node_id, "EXTRACTED", paper_node_id)

    entity_node_ids: dict[str, str] = {}
    entities = [
        *extraction.research_problems,
        *extraction.methods,
        *extraction.datasets,
        *extraction.metrics,
    ]
    for entity in entities:
        node_id = _entity_id(paper.paper_id, entity)
        entity_node_ids[entity.entity_id] = node_id
        add_node(
            GraphNode(
                id=node_id,
                label=entity.entity_type.value,
                properties={
                    "entity_type": entity.entity_type.value,
                    "canonical_name": entity.canonical_name,
                },
            )
        )
        add_edge(
            paper_node_id,
            _PAPER_RELATION[entity.entity_type],
            node_id,
        )
        add_edge(run_node_id, "ACCEPTED", node_id)
        for evidence in entity.evidence:
            add_edge(node_id, "SUPPORTED_BY", add_evidence(evidence))

    for finding in extraction.findings:
        finding_node_id = f"finding:{finding.finding_id}"
        add_node(
            GraphNode(
                id=finding_node_id,
                label="Finding",
                properties=_finding_properties(paper.paper_id, finding, run_id),
            )
        )
        add_edge(paper_node_id, "REPORTS", finding_node_id)
        add_edge(run_node_id, "ACCEPTED", finding_node_id)
        for evidence in finding.evidence:
            add_edge(
                finding_node_id,
                "SUPPORTED_BY",
                add_evidence(evidence),
            )
        if finding.metric_id in entity_node_ids:
            add_edge(
                finding_node_id,
                "HAS_METRIC",
                entity_node_ids[finding.metric_id],
            )
        if finding.compared_with in entity_node_ids:
            add_edge(
                finding_node_id,
                "COMPARES_WITH",
                entity_node_ids[finding.compared_with],
            )

    return GraphSlice(
        nodes=sorted(nodes.values(), key=lambda node: node.id),
        edges=sorted(
            edges.values(),
            key=lambda edge: (edge.source, edge.relation, edge.target),
        ),
    )
