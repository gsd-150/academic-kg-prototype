import { nodeProvenance, type GraphProvenance } from "../graph";
import type { GraphNode, GraphSlice } from "../types";

interface ComparisonRow {
  id: string;
  paperId: string;
  paperTitle: string;
  methods: string;
  datasets: string;
  metrics: string;
  finding: string;
  value: string;
}

function entityNames(
  graph: GraphSlice,
  provenance: GraphProvenance,
  finding: Extract<GraphNode, { label: "Finding" }>,
  label: "Method" | "Dataset" | "Metric",
): string {
  const paperNode = graph.nodes.find(
    (node) =>
      node.label === "Paper" &&
      node.properties.paper_id === finding.properties.paper_id,
  );
  const relationMatches = (targetId: string) =>
    graph.edges.some((edge) => {
      if (edge.target !== targetId) {
        return false;
      }
      if (label === "Method") {
        return (
          (edge.relation === "COMPARES_WITH" &&
            edge.source === finding.id) ||
          (edge.relation === "USES_METHOD" &&
            edge.source === paperNode?.id)
        );
      }
      if (label === "Dataset") {
        return (
          edge.relation === "EVALUATED_ON" &&
          edge.source === paperNode?.id
        );
      }
      return (
        (edge.relation === "HAS_METRIC" &&
          edge.source === finding.id) ||
        (edge.relation === "USES_METRIC" &&
          edge.source === paperNode?.id)
      );
    });
  // Shared canonical entities carry no run fields; their run ownership comes
  // from ACCEPTED/COMPARES_WITH provenance edges in the same slice.
  const names = graph.nodes
    .filter(
      (
        node,
      ): node is Extract<GraphNode, { label: typeof label }> =>
        node.label === label &&
        (provenance.runIdsByNode
          .get(node.id)
          ?.has(finding.properties.run_id) ??
          false) &&
        relationMatches(node.id),
    )
    .map((node) => node.properties.canonical_name);
  return names.length > 0 ? names.join(", ") : "—";
}

export function buildComparisonRows(graph: GraphSlice): ComparisonRow[] {
  const papers = new Map(
    graph.nodes
      .filter(
        (node): node is Extract<GraphNode, { label: "Paper" }> =>
          node.label === "Paper",
      )
      .map((node) => [node.properties.paper_id, node.properties]),
  );
  const provenance = nodeProvenance(graph);
  return graph.nodes
    .filter(
      (node): node is Extract<GraphNode, { label: "Finding" }> =>
        node.label === "Finding",
    )
    .map((node) => {
      const paperId = node.properties.paper_id;
      return {
        id: node.id,
        paperId,
        paperTitle: papers.get(paperId)?.title ?? paperId,
        methods: entityNames(graph, provenance, node, "Method"),
        datasets: entityNames(graph, provenance, node, "Dataset"),
        metrics: entityNames(graph, provenance, node, "Metric"),
        finding: node.properties.claim_text,
        value: node.properties.value
          ? `${node.properties.value}${node.properties.unit ? ` ${node.properties.unit}` : ""}`
          : "—",
      };
    });
}

interface ComparisonTableProps {
  graph: GraphSlice;
  selectedPaperId: string | null;
  onClearPaper: () => void;
}

export default function ComparisonTable({
  graph,
  selectedPaperId,
  onClearPaper,
}: ComparisonTableProps) {
  const rows = buildComparisonRows(graph).filter(
    (row) => selectedPaperId === null || row.paperId === selectedPaperId,
  );

  return (
    <section className="comparison-section" aria-labelledby="comparison-heading">
      <div className="comparison-heading-row">
        <div>
          <p className="eyebrow">Across the literature</p>
          <h2 id="comparison-heading">Cross-paper comparison</h2>
        </div>
        {selectedPaperId && (
          <button className="text-button" type="button" onClick={onClearPaper}>
            Show all papers
          </button>
        )}
      </div>
      <div className="comparison-table-wrap">
        <table aria-label="Cross-paper comparison">
          <thead>
            <tr>
              <th scope="col">Paper</th>
              <th scope="col">Method</th>
              <th scope="col">Dataset</th>
              <th scope="col">Metric</th>
              <th scope="col">Finding</th>
              <th scope="col">Value</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="table-empty">
                  Findings will appear here after extraction.
                </td>
              </tr>
            ) : (
              rows.map((row) => (
                <tr key={row.id}>
                  <th scope="row">
                    {row.paperTitle}
                    <small>{row.paperId}</small>
                  </th>
                  <td>{row.methods}</td>
                  <td>{row.datasets}</td>
                  <td>{row.metrics}</td>
                  <td>{row.finding}</td>
                  <td>{row.value}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
