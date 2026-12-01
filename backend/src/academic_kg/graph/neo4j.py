import json
from collections import defaultdict
from typing import Any

from neo4j import GraphDatabase

from academic_kg.config import Settings
from academic_kg.graph.base import (
    APPROVED_NODE_LABELS,
    APPROVED_RELATION_SIGNATURES,
    APPROVED_RELATION_TYPES,
    PUBLIC_EDGE_PROPERTIES,
    GraphNode,
    GraphSlice,
    materialize_public_node_properties,
    relation_signature_is_approved,
    repository_node_id,
)
from academic_kg.graph.memory import _validate_graph_query
from academic_kg.graph.projection import project_extraction
from academic_kg.models import EntityType, Finding, PaperRecord, ResearchExtraction


_ENTITY_LABELS = tuple(entity_type.value for entity_type in EntityType)
_PAPER_ENTITY_RELATIONS = (
    "INVESTIGATES",
    "USES_METHOD",
    "EVALUATED_ON",
    "USES_METRIC",
)
_READ_LIMIT = 1000
_RELATION_SIGNATURE_RECORDS = [
    {
        "relation": relation,
        "source": source,
        "target": target,
    }
    for relation, signatures in APPROVED_RELATION_SIGNATURES.items()
    for source, target in sorted(signatures)
]


class Neo4jGraphRepository:
    """Neo4j-backed repository with bounded reads and parameterised data values."""

    def __init__(self, driver: Any) -> None:
        self._driver = driver
        self._ensure_constraints()

    @classmethod
    def from_settings(cls, settings: Settings) -> "Neo4jGraphRepository":
        driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        return cls(driver)

    def _ensure_constraints(self) -> None:
        with self._driver.session() as session:
            for label in APPROVED_NODE_LABELS:
                constraint_name = f"{label.casefold()}_id_unique"
                session.run(
                    f"CREATE CONSTRAINT `{constraint_name}` IF NOT EXISTS "
                    f"FOR (n:`{label}`) REQUIRE n.id IS UNIQUE"
                )

    def health(self) -> bool:
        try:
            self._driver.verify_connectivity()
        except Exception:
            return False
        return True

    @staticmethod
    def _save_paper_tx(transaction: Any, paper: PaperRecord) -> None:
        transaction.run(
            """
            MERGE (paper:Paper {id: $id})
            SET paper += $properties
            """,
            id=f"paper:{paper.paper_id}",
            properties={
                **paper.model_dump(mode="json"),
                "payload_json": paper.model_dump_json(),
            },
        )

    def save_papers(self, papers: list[PaperRecord]) -> None:
        for paper in papers:
            with self._driver.session() as session:
                session.execute_write(self._save_paper_tx, paper)

    @staticmethod
    def _upsert_tx(
        transaction: Any,
        paper: PaperRecord,
        extraction: ResearchExtraction,
    ) -> None:
        graph = project_extraction(paper, extraction)
        # Replaying a (run, paper) key with fewer assertions must not retain
        # the previous replay's scoped findings, evidence, or ACCEPTED edges.
        transaction.run(
            """
            MATCH (stale)
            WHERE stale.id STARTS WITH $scope_prefix
            DETACH DELETE stale
            """,
            scope_prefix=f"{paper.paper_id}|run:{extraction.run.run_id}|",
        )
        transaction.run(
            """
            MATCH (run:ExtractionRun {id: $run_node_id})-[accepted:ACCEPTED]->()
            DELETE accepted
            """,
            run_node_id=f"run:{extraction.run.run_id}:{paper.paper_id}",
        )
        projection_labels = {
            node.id: node.label for node in graph.nodes
        }
        scoped_ids = {
            node.id: repository_node_id(
                paper.paper_id,
                extraction.run.run_id,
                node.label,
                node.id,
            )
            for node in graph.nodes
        }
        nodes_by_label: dict[str, list[dict[str, object]]] = defaultdict(list)
        for node in graph.nodes:
            properties = dict(node.properties)
            if node.label == "Paper":
                properties["payload_json"] = paper.model_dump_json()
            elif node.label == "ExtractionRun":
                properties["extraction_json"] = extraction.model_dump_json()
            nodes_by_label[node.label].append(
                {"id": scoped_ids[node.id], "properties": properties}
            )

        for label in APPROVED_NODE_LABELS:
            nodes = nodes_by_label.get(label)
            if not nodes:
                continue
            transaction.run(
                f"""
                UNWIND $nodes AS node
                MERGE (stored:`{label}` {{id: node.id}})
                SET stored += node.properties
                """,
                nodes=nodes,
            )

        edges_by_relation: dict[str, list[dict[str, object]]] = defaultdict(list)
        for edge in graph.edges:
            if not relation_signature_is_approved(
                edge.relation,
                projection_labels[edge.source],
                projection_labels[edge.target],
            ):
                raise ValueError(
                    "projection emitted an unapproved relation signature"
                )
            edges_by_relation[edge.relation].append(
                {
                    "source": scoped_ids[edge.source],
                    "source_label": projection_labels[edge.source],
                    "target": scoped_ids[edge.target],
                    "target_label": projection_labels[edge.target],
                    "properties": edge.properties,
                }
            )
        for relation in APPROVED_RELATION_TYPES:
            edges = edges_by_relation.get(relation)
            if not edges:
                continue
            transaction.run(
                f"""
                UNWIND $edges AS edge
                MATCH (source {{id: edge.source}})
                MATCH (target {{id: edge.target}})
                WHERE size(labels(source)) = 1
                  AND labels(source)[0] = edge.source_label
                  AND size(labels(target)) = 1
                  AND labels(target)[0] = edge.target_label
                MERGE (source)-[stored:`{relation}`]->(target)
                SET stored += edge.properties
                """,
                edges=edges,
            )

    def upsert(self, paper: PaperRecord, extraction: ResearchExtraction) -> None:
        if paper.paper_id != extraction.paper_id:
            raise ValueError("paper_id must match extraction.paper_id")
        with self._driver.session() as session:
            session.execute_write(self._upsert_tx, paper, extraction)

    def list_papers(self) -> list[PaperRecord]:
        with self._driver.session() as session:
            payloads = self._paged_payloads(
                session,
                """
                MATCH (paper:Paper)
                WHERE paper.payload_json IS NOT NULL
                  AND ($after_id IS NULL OR paper.id > $after_id)
                RETURN paper.id AS id, paper.payload_json AS payload
                ORDER BY paper.id
                LIMIT $limit
                """,
                {},
            )
        return [
            PaperRecord.model_validate_json(payload)
            for payload in payloads
        ]

    def get_run(self, run_id: str) -> list[ResearchExtraction]:
        with self._driver.session() as session:
            payloads = self._paged_payloads(
                session,
                """
                MATCH (run:ExtractionRun)
                WHERE run.run_id = $run_id
                  AND run.extraction_json IS NOT NULL
                  AND ($after_id IS NULL OR run.id > $after_id)
                RETURN run.id AS id, run.extraction_json AS payload
                ORDER BY run.id
                LIMIT $limit
                """,
                {"run_id": run_id},
            )
        return [
            ResearchExtraction.model_validate_json(payload)
            for payload in payloads
        ]

    @staticmethod
    def _paged_payloads(
        session: Any,
        query: str,
        parameters: dict[str, object],
    ) -> list[str]:
        payloads: list[str] = []
        after_id: str | None = None
        while True:
            records = list(
                session.run(
                    query,
                    **parameters,
                    after_id=after_id,
                    limit=_READ_LIMIT,
                )
            )
            if not records:
                break
            payloads.extend(record["payload"] for record in records)
            next_after_id = str(records[-1]["id"])
            if after_id is not None and next_after_id <= after_id:
                raise RuntimeError("Neo4j keyset pagination did not advance")
            after_id = next_after_id
            if len(records) < _READ_LIMIT:
                break
        return payloads

    def graph_slice(
        self,
        paper_ids: list[str] | None,
        entity_types: list[EntityType] | None,
        min_confidence: float,
        limit: int,
    ) -> GraphSlice:
        _validate_graph_query(min_confidence, limit)
        selected_labels = (
            [entity_type.value for entity_type in entity_types]
            if entity_types is not None
            else list(_ENTITY_LABELS)
        )
        with self._driver.session() as session:
            records = session.run(
                """
                MATCH (node)
                WHERE (
                    $paper_ids IS NULL
                    OR node.paper_id IN $paper_ids
                    OR (
                        ANY(
                            label IN labels(node)
                            WHERE label IN $entity_labels
                        )
                        AND EXISTS {
                            MATCH (paper:Paper)-[paper_relation]->(node)
                            WHERE paper.paper_id IN $paper_ids
                              AND type(paper_relation)
                                  IN $paper_entity_relations
                        }
                    )
                  )
                  AND size(labels(node)) = 1
                  AND labels(node)[0] IN $allowed_labels
                  AND (
                    NONE(label IN labels(node) WHERE label IN $entity_labels)
                    OR ANY(label IN labels(node) WHERE label IN $selected_labels)
                  )
                  AND (
                    NOT 'Finding' IN labels(node)
                    OR coalesce(node.confidence, 0.0) >= $min_confidence
                  )
                RETURN node.id AS id, labels(node)[0] AS label,
                       properties(node) AS properties
                ORDER BY node.id
                LIMIT $limit
                """,
                paper_ids=paper_ids,
                paper_entity_relations=list(_PAPER_ENTITY_RELATIONS),
                allowed_labels=list(APPROVED_NODE_LABELS),
                entity_labels=list(_ENTITY_LABELS),
                selected_labels=selected_labels,
                min_confidence=min_confidence,
                limit=limit,
            )
            nodes = []
            for record in records:
                if record["label"] not in APPROVED_NODE_LABELS:
                    continue
                try:
                    properties = materialize_public_node_properties(
                        record["label"],
                        dict(record["properties"]),
                    )
                except (ValueError, TypeError, OverflowError, RecursionError):
                    continue
                if properties is None:
                    continue
                nodes.append(
                    GraphNode(
                        id=record["id"],
                        label=record["label"],
                        properties=properties,
                    )
                )
            node_ids = [node.id for node in nodes]
            node_id_set = set(node_ids)
            node_labels = {node.id: node.label for node in nodes}
            edge_records = session.run(
                """
                MATCH (source)-[relation]->(target)
                WHERE source.id IN $node_ids AND target.id IN $node_ids
                  AND size(labels(source)) = 1
                  AND size(labels(target)) = 1
                  AND type(relation) IN $allowed_relations
                  AND ANY(
                    signature IN $allowed_signatures
                    WHERE signature.relation = type(relation)
                      AND signature.source = labels(source)[0]
                      AND signature.target = labels(target)[0]
                  )
                RETURN source.id AS source, type(relation) AS relation,
                       target.id AS target, properties(relation) AS properties
                ORDER BY source, relation, target
                LIMIT $limit
                """,
                node_ids=node_ids,
                allowed_relations=list(APPROVED_RELATION_TYPES),
                allowed_signatures=_RELATION_SIGNATURE_RECORDS,
                limit=limit,
            )
            return GraphSlice(
                nodes=nodes,
                edges=[
                    {
                        "source": record["source"],
                        "relation": record["relation"],
                        "target": record["target"],
                        "properties": {
                            key: value
                            for key, value in dict(record["properties"]).items()
                            if key in PUBLIC_EDGE_PROPERTIES[record["relation"]]
                        },
                    }
                    for record in edge_records
                    if record["relation"] in APPROVED_RELATION_TYPES
                    and record["source"] in node_id_set
                    and record["target"] in node_id_set
                    and relation_signature_is_approved(
                        record["relation"],
                        node_labels[record["source"]],
                        node_labels[record["target"]],
                    )
                ],
            )

    def findings_for_paper(self, paper_id: str) -> list[Finding]:
        # Stored timestamps keep their source UTC offsets, so lexicographic
        # ORDER BY cannot pick the chronologically latest run; compare parsed
        # datetimes exactly like the memory repository does.
        with self._driver.session() as session:
            payloads = self._paged_payloads(
                session,
                """
                MATCH (run:ExtractionRun)
                WHERE run.paper_id = $paper_id
                  AND run.extraction_json IS NOT NULL
                  AND ($after_id IS NULL OR run.id > $after_id)
                RETURN run.id AS id, run.extraction_json AS payload
                ORDER BY run.id
                LIMIT $limit
                """,
                {"paper_id": paper_id},
            )
        latest: ResearchExtraction | None = None
        for payload in payloads:
            extraction = ResearchExtraction.model_validate_json(payload)
            candidate_order = (
                extraction.run.completed_at,
                extraction.run.run_id,
            )
            if latest is None or candidate_order >= (
                latest.run.completed_at,
                latest.run.run_id,
            ):
                latest = extraction
        if latest is None:
            return []
        return [finding.model_copy(deep=True) for finding in latest.findings]

    def close(self) -> None:
        self._driver.close()
