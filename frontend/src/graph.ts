import type { ElementDefinition } from "cytoscape";

import type {
  GraphEdge,
  GraphFilters,
  GraphNode,
  GraphSlice,
  JsonValue,
} from "./types";

const FILTERABLE_ENTITY_LABELS = new Set([
  "ResearchProblem",
  "Method",
  "Dataset",
  "Metric",
]);

function propertyString(
  properties: Record<string, JsonValue> | object,
  key: string,
): string | undefined {
  const value = (properties as Record<string, JsonValue>)[key];
  return typeof value === "string" ? value : undefined;
}

function nodePaperId(node: GraphNode): string | undefined {
  return propertyString(node.properties, "paper_id");
}

function nodeRunId(node: GraphNode | undefined): string | undefined {
  return node
    ? propertyString(node.properties, "run_id")
    : undefined;
}

export function graphNodeDisplayName(node: GraphNode): string {
  switch (node.label) {
    case "Paper":
      return node.properties.title;
    case "Finding":
      return node.properties.claim_text;
    case "EvidenceSpan":
      return `Evidence ${node.properties.sentence_index + 1}`;
    case "ExtractionRun":
      return `${node.properties.mode} run`;
    default:
      return node.properties.canonical_name;
  }
}

export function effectiveEdgeId(edge: GraphEdge): string {
  if (edge.id) {
    return edge.id;
  }
  return [edge.source, edge.relation, edge.target]
    .map(encodeURIComponent)
    .join(":")
    .replace(/^/, "edge:");
}

export function toCytoscapeElements(
  graph: GraphSlice,
): ElementDefinition[] {
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const nodes: ElementDefinition[] = graph.nodes.map((node) => ({
    group: "nodes",
    data: {
      ...node.properties,
      id: node.id,
      label: node.label,
      displayName: graphNodeDisplayName(node),
      paperId: nodePaperId(node),
      runId: nodeRunId(node),
    },
  }));
  const edges: ElementDefinition[] = graph.edges.map((edge) => ({
    group: "edges",
    data: {
      ...edge.properties,
      id: effectiveEdgeId(edge),
      source: edge.source,
      relation: edge.relation,
      target: edge.target,
      runId:
        propertyString(edge.properties, "run_id") ??
        nodeRunId(nodesById.get(edge.source)) ??
        nodeRunId(nodesById.get(edge.target)),
    },
  }));
  return [...nodes, ...edges];
}

function matchingPaperIds(
  graph: GraphSlice,
  filters: GraphFilters,
): Set<string> | null {
  const query = filters.paperSearch.trim().toLocaleLowerCase();
  const hasPaperConstraint =
    filters.paperIds.length > 0 || query.length > 0 || filters.year !== null;
  if (!hasPaperConstraint) {
    return null;
  }
  return new Set(
    graph.nodes
      .filter(
        (node): node is Extract<GraphNode, { label: "Paper" }> =>
          node.label === "Paper",
      )
      .filter((node) => {
        const paper = node.properties;
        const matchesSelection =
          filters.paperIds.length === 0 ||
          filters.paperIds.includes(paper.paper_id);
        const matchesYear =
          filters.year === null || paper.year === filters.year;
        const searchable = [
          paper.title,
          paper.paper_id,
          paper.abstract,
          paper.source,
          paper.year === null ? "" : String(paper.year),
        ]
          .join(" ")
          .toLocaleLowerCase();
        return matchesSelection && matchesYear && searchable.includes(query);
      })
      .map((node) => node.properties.paper_id),
  );
}

export interface GraphProvenance {
  paperIdsByNode: Map<string, Set<string>>;
  runIdsByNode: Map<string, Set<string>>;
}

function addProvenance(
  valuesByNode: Map<string, Set<string>>,
  nodeId: string,
  value: string | undefined,
) {
  if (value === undefined) {
    return;
  }
  const values = valuesByNode.get(nodeId) ?? new Set<string>();
  values.add(value);
  valuesByNode.set(nodeId, values);
}

export function nodeProvenance(graph: GraphSlice): GraphProvenance {
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const paperIdsByNode = new Map<string, Set<string>>();
  const runIdsByNode = new Map<string, Set<string>>();

  for (const node of graph.nodes) {
    addProvenance(paperIdsByNode, node.id, nodePaperId(node));
    addProvenance(runIdsByNode, node.id, nodeRunId(node));
  }

  for (const edge of graph.edges) {
    const source = nodesById.get(edge.source);
    const target = nodesById.get(edge.target);
    if (!source || !target) {
      continue;
    }
    if (source.label === "Paper") {
      addProvenance(
        paperIdsByNode,
        target.id,
        source.properties.paper_id,
      );
    }
    if (source.label === "ExtractionRun") {
      addProvenance(
        paperIdsByNode,
        target.id,
        source.properties.paper_id,
      );
      addProvenance(
        runIdsByNode,
        target.id,
        source.properties.run_id,
      );
    }
    if (target.label === "EvidenceSpan") {
      addProvenance(
        paperIdsByNode,
        source.id,
        target.properties.paper_id,
      );
      addProvenance(
        runIdsByNode,
        source.id,
        target.properties.run_id,
      );
    }
    if (source.label === "Finding") {
      addProvenance(
        paperIdsByNode,
        target.id,
        source.properties.paper_id,
      );
      addProvenance(
        runIdsByNode,
        target.id,
        source.properties.run_id,
      );
    }
  }
  return { paperIdsByNode, runIdsByNode };
}

function intersects(
  left: Set<string> | undefined,
  right: Set<string>,
): boolean {
  return left !== undefined && [...left].some((value) => right.has(value));
}

function matchesFilters(
  node: GraphNode,
  filters: GraphFilters,
  visiblePaperIds: Set<string> | null,
  visibleRunIds: Set<string> | null,
  provenance: GraphProvenance,
): boolean {
  if (
    visiblePaperIds !== null &&
    !intersects(provenance.paperIdsByNode.get(node.id), visiblePaperIds)
  ) {
    return false;
  }
  if (
    visibleRunIds !== null &&
    node.label !== "Paper" &&
    !intersects(provenance.runIdsByNode.get(node.id), visibleRunIds)
  ) {
    return false;
  }
  if (
    FILTERABLE_ENTITY_LABELS.has(node.label) &&
    filters.entityTypes.length > 0 &&
    !filters.entityTypes.includes(
      node.label as GraphFilters["entityTypes"][number],
    )
  ) {
    return false;
  }
  return !(
    node.label === "Finding" &&
    node.properties.confidence < filters.minConfidence
  );
}

function cloneNode(node: GraphNode): GraphNode {
  return {
    ...node,
    properties: { ...node.properties },
  } as GraphNode;
}

function cloneEdge(edge: GraphEdge): GraphEdge {
  return {
    ...edge,
    properties: { ...edge.properties },
  };
}

function edgeHasConsistentRun(
  edge: GraphEdge,
  nodesById: Map<string, GraphNode>,
  visibleRunIds: Set<string> | null,
): boolean {
  const explicitRunId = propertyString(edge.properties, "run_id");
  const sourceRunId = nodeRunId(nodesById.get(edge.source));
  const targetRunId = nodeRunId(nodesById.get(edge.target));
  const endpointRunIds = [sourceRunId, targetRunId].filter(
    (runId): runId is string => runId !== undefined,
  );

  if (
    new Set(endpointRunIds).size > 1 ||
    (explicitRunId !== undefined &&
      endpointRunIds.some((runId) => runId !== explicitRunId))
  ) {
    return false;
  }
  const runId = explicitRunId ?? endpointRunIds[0];
  return visibleRunIds === null || runId === undefined || visibleRunIds.has(runId);
}

export function filterGraph(
  graph: GraphSlice,
  filters: GraphFilters,
): GraphSlice {
  const visiblePaperIds = matchingPaperIds(graph, filters);
  const visibleRunIds =
    filters.extractionModes.length === 0
      ? null
      : new Set(
          graph.nodes
            .filter(
              (
                node,
              ): node is Extract<GraphNode, { label: "ExtractionRun" }> =>
                node.label === "ExtractionRun" &&
                filters.extractionModes.includes(node.properties.mode),
            )
            .map((node) => node.properties.run_id),
        );
  const provenance = nodeProvenance(graph);
  const filteredNodes = graph.nodes.filter((node) =>
    matchesFilters(
      node,
      filters,
      visiblePaperIds,
      visibleRunIds,
      provenance,
    ),
  );
  const initialNodeIds = new Set(filteredNodes.map((node) => node.id));
  const nodesById = new Map(graph.nodes.map((node) => [node.id, node]));
  const endpointSafeEdges = graph.edges.filter(
    (edge) =>
      initialNodeIds.has(edge.source) &&
      initialNodeIds.has(edge.target) &&
      edgeHasConsistentRun(edge, nodesById, visibleRunIds),
  );
  const supportedEvidenceIds = new Set(
    endpointSafeEdges
      .filter((edge) => edge.relation === "SUPPORTED_BY")
      .map((edge) => edge.target),
  );
  const nodesWithoutOrphanEvidence = filteredNodes.filter(
    (node) =>
      node.label !== "EvidenceSpan" || supportedEvidenceIds.has(node.id),
  );
  const finalNodeIds = new Set(
    nodesWithoutOrphanEvidence.map((node) => node.id),
  );
  const finalEdges = endpointSafeEdges.filter(
    (edge) =>
      finalNodeIds.has(edge.source) && finalNodeIds.has(edge.target),
  );

  return {
    nodes: nodesWithoutOrphanEvidence.map(cloneNode),
    edges: finalEdges.map(cloneEdge),
  };
}
