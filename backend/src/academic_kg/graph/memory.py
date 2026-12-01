from academic_kg.graph.base import (
    GraphEdge,
    GraphNode,
    GraphSlice,
    materialize_public_node_properties,
    relation_signature_is_approved,
    repository_node_id,
)
from academic_kg.graph.projection import project_extraction
from academic_kg.models import EntityType, Finding, PaperRecord, ResearchExtraction


_ENTITY_LABELS = {entity_type.value for entity_type in EntityType}


def _validate_graph_query(min_confidence: float, limit: int) -> None:
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")


class MemoryGraphRepository:
    """Process-local graph repository with deterministic, defensive reads."""

    def __init__(self) -> None:
        self._papers: dict[str, PaperRecord] = {}
        self._extractions: dict[tuple[str, str], ResearchExtraction] = {}
        self._graphs: dict[tuple[str, str], GraphSlice] = {}
        self._latest_by_paper: dict[str, tuple[str, str]] = {}

    def health(self) -> bool:
        return True

    def save_papers(self, papers: list[PaperRecord]) -> None:
        for paper in papers:
            self._papers[paper.paper_id] = paper.model_copy(deep=True)

    def upsert(self, paper: PaperRecord, extraction: ResearchExtraction) -> None:
        if paper.paper_id != extraction.paper_id:
            raise ValueError("paper_id must match extraction.paper_id")
        # Project before staging so a projection failure leaves no partial
        # paper or extraction state behind.
        graph = project_extraction(paper, extraction).model_copy(deep=True)
        self.save_papers([paper])
        key = (extraction.run.run_id, paper.paper_id)
        self._extractions[key] = extraction.model_copy(deep=True)
        self._graphs[key] = graph

        prior_key = self._latest_by_paper.get(paper.paper_id)
        if prior_key is None:
            self._latest_by_paper[paper.paper_id] = key
        else:
            prior = self._extractions[prior_key]
            current_order = (extraction.run.completed_at, extraction.run.run_id)
            prior_order = (prior.run.completed_at, prior.run.run_id)
            if current_order >= prior_order:
                self._latest_by_paper[paper.paper_id] = key

    def list_papers(self) -> list[PaperRecord]:
        return [
            self._papers[paper_id].model_copy(deep=True)
            for paper_id in sorted(self._papers)
        ]

    def get_run(self, run_id: str) -> list[ResearchExtraction]:
        return [
            extraction.model_copy(deep=True)
            for (stored_run_id, _), extraction in sorted(self._extractions.items())
            if stored_run_id == run_id
        ]

    def graph_slice(
        self,
        paper_ids: list[str] | None,
        entity_types: list[EntityType] | None,
        min_confidence: float,
        limit: int,
    ) -> GraphSlice:
        _validate_graph_query(min_confidence, limit)
        selected_papers = set(paper_ids) if paper_ids is not None else None
        selected_labels = (
            {entity_type.value for entity_type in entity_types}
            if entity_types is not None
            else None
        )
        nodes: dict[str, GraphNode] = {}
        edges: dict[tuple[str, str, str], GraphEdge] = {}

        for (run_id, paper_id), graph in sorted(self._graphs.items()):
            if selected_papers is not None and paper_id not in selected_papers:
                continue
            scoped_ids = {
                node.id: repository_node_id(
                    paper_id,
                    run_id,
                    node.label,
                    node.id,
                )
                for node in graph.nodes
            }
            projection_labels = {
                node.id: node.label for node in graph.nodes
            }
            for node in graph.nodes:
                if (
                    node.label in _ENTITY_LABELS
                    and selected_labels is not None
                    and node.label not in selected_labels
                ):
                    continue
                if (
                    node.label == "Finding"
                    and float(node.properties.get("confidence", 0)) < min_confidence
                ):
                    continue
                scoped_id = scoped_ids[node.id]
                properties = (
                    node.properties
                    if node.label != "Paper"
                    else self._papers[paper_id].model_dump(mode="json")
                )
                public_properties = materialize_public_node_properties(
                    node.label,
                    dict(properties),
                )
                if public_properties is None:
                    raise ValueError(
                        f"memory repository contains invalid {node.label} "
                        "public properties"
                    )
                nodes[scoped_id] = node.model_copy(
                    deep=True,
                    update={
                        "id": scoped_id,
                        "properties": public_properties,
                    },
                )
            for edge in graph.edges:
                if not relation_signature_is_approved(
                    edge.relation,
                    projection_labels[edge.source],
                    projection_labels[edge.target],
                ):
                    raise ValueError(
                        "projection emitted an unapproved relation signature"
                    )
                scoped_source = scoped_ids[edge.source]
                scoped_target = scoped_ids[edge.target]
                edges[
                    (scoped_source, edge.relation, scoped_target)
                ] = edge.model_copy(
                    deep=True,
                    update={
                        "source": scoped_source,
                        "target": scoped_target,
                    },
                )

        limited_nodes = dict(
            list(sorted(nodes.items(), key=lambda item: item[0]))[:limit]
        )
        bounded_edges = [
            edge
            for _, edge in sorted(edges.items(), key=lambda item: item[0])
            if edge.source in limited_nodes and edge.target in limited_nodes
        ][:limit]
        return GraphSlice(
            nodes=list(limited_nodes.values()),
            edges=bounded_edges,
        )

    def findings_for_paper(self, paper_id: str) -> list[Finding]:
        key = self._latest_by_paper.get(paper_id)
        if key is None:
            return []
        return [
            finding.model_copy(deep=True)
            for finding in self._extractions[key].findings
        ]

    def close(self) -> None:
        return None
