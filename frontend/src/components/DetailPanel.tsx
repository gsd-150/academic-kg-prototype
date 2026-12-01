import { graphNodeDisplayName } from "../graph";
import type {
  ExtractionRun,
  FindingDetail,
  GraphNode,
} from "../types";

type EvidenceNode = Extract<GraphNode, { label: "EvidenceSpan" }>;

interface DetailPanelProps {
  node: GraphNode | null;
  finding: FindingDetail | null;
  findingRun: ExtractionRun | null;
  findingRunCounts: {
    accepted: number;
    rejected: number;
  } | null;
  linkedEvidence: EvidenceNode[];
  loadingFinding: boolean;
  findingError: string | null;
  onRetryFinding: () => void;
}

function Metadata({
  items,
}: {
  items: Array<[label: string, value: string | number | null | undefined]>;
}) {
  return (
    <dl className="metadata-list">
      {items
        .filter(([, value]) => value !== null && value !== undefined && value !== "")
        .map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
    </dl>
  );
}

function ExactEvidence({ finding }: { finding: FindingDetail }) {
  if (finding.evidence.length === 0) {
    return <p className="muted-copy">No evidence spans were returned.</p>;
  }
  return (
    <div className="evidence-stack">
      {finding.evidence.map((evidence) => (
        <figure
          className="evidence-card"
          key={`${evidence.sentence_index}:${evidence.start_char}:${evidence.end_char}`}
        >
          <blockquote>
            <mark>{evidence.sentence_text}</mark>
          </blockquote>
          <figcaption>
            Sentence {evidence.sentence_index + 1} · characters{" "}
            {evidence.start_char}–{evidence.end_char}
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

export default function DetailPanel({
  node,
  finding,
  findingRun,
  findingRunCounts,
  linkedEvidence,
  loadingFinding,
  findingError,
  onRetryFinding,
}: DetailPanelProps) {
  return (
    <aside className="panel detail-panel" aria-labelledby="details-heading">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Inspect provenance</p>
          <h2 id="details-heading">Node details</h2>
        </div>
      </div>

      {!node ? (
        <div className="empty-state">
          <h3>Select a node</h3>
          <p>Choose a canvas node or use the accessible node controls.</p>
        </div>
      ) : (
        <article className="node-detail">
          <span className={`node-type node-type-${node.label}`}>
            {node.label}
          </span>
          <h3>{graphNodeDisplayName(node)}</h3>

          {node.label === "Paper" && (
            <>
              <p className="abstract">{node.properties.abstract}</p>
              <Metadata
                items={[
                  ["Paper ID", node.properties.paper_id],
                  ["Year", node.properties.year],
                  ["Source", node.properties.source],
                  ["DOI", node.properties.doi],
                ]}
              />
            </>
          )}

          {(
            [
              "ResearchProblem",
              "Method",
              "Dataset",
              "Metric",
            ] as const
          ).includes(
            node.label as
              | "ResearchProblem"
              | "Method"
              | "Dataset"
              | "Metric",
          ) &&
            node.label !== "Paper" &&
            node.label !== "Finding" &&
            node.label !== "EvidenceSpan" &&
            node.label !== "ExtractionRun" && (
              <>
                <p className="abstract">
                  Canonical entity linked through paper, run, and evidence
                  relationships.
                </p>
                <Metadata
                  items={[
                    ["Canonical name", node.properties.canonical_name],
                    ["Entity type", node.properties.entity_type],
                  ]}
                />
              </>
            )}

          {node.label === "Finding" && (
            <>
              <Metadata
                items={[
                  [
                    "Confidence",
                    `${Math.round(node.properties.confidence * 100)}%`,
                  ],
                  ["Direction", node.properties.direction],
                  [
                    "Reported value",
                    node.properties.value
                      ? `${node.properties.value}${node.properties.unit ? ` ${node.properties.unit}` : ""}`
                      : null,
                  ],
                  ["Paper ID", node.properties.paper_id],
                  ["Run ID", node.properties.run_id],
                ]}
              />
              {findingRun && (
                <section
                  className="evidence-section"
                  aria-labelledby="finding-run-heading"
                >
                  <h4 id="finding-run-heading">Extraction run</h4>
                  <Metadata
                    items={[
                      ["Mode", findingRun.mode],
                      ["Model", findingRun.model],
                      ["Prompt version", findingRun.prompt_version],
                      ["Ontology version", findingRun.ontology_version],
                      ["Schema version", findingRun.schema_version],
                      ["Started", findingRun.started_at],
                      ["Completed", findingRun.completed_at],
                      ["Accepted", findingRunCounts?.accepted],
                      ["Rejected", findingRunCounts?.rejected],
                    ]}
                  />
                </section>
              )}
              <section className="evidence-section" aria-labelledby="evidence-heading">
                <h4 id="evidence-heading">Exact supporting evidence</h4>
                {loadingFinding ? (
                  <p className="loading-line" role="status">
                    Loading evidence…
                  </p>
                ) : findingError ? (
                  <div className="inline-error" role="alert">
                    <p>{findingError}</p>
                    <button type="button" onClick={onRetryFinding}>
                      Retry evidence
                    </button>
                  </div>
                ) : finding ? (
                  <ExactEvidence finding={finding} />
                ) : linkedEvidence.length > 0 ? (
                  <div className="evidence-stack">
                    {linkedEvidence.map((evidence) => (
                      <figure className="evidence-card" key={evidence.id}>
                        <blockquote>
                          <mark>{evidence.properties.sentence_text}</mark>
                        </blockquote>
                        <figcaption>
                          Graph-linked evidence · sentence{" "}
                          {evidence.properties.sentence_index + 1}
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                ) : (
                  <p className="muted-copy">No linked evidence is visible.</p>
                )}
              </section>
            </>
          )}

          {node.label === "EvidenceSpan" && (
            <>
              <figure className="evidence-card">
                <blockquote>
                  <mark>{node.properties.sentence_text}</mark>
                </blockquote>
              </figure>
              <Metadata
                items={[
                  ["Sentence", node.properties.sentence_index + 1],
                  [
                    "Character range",
                    `${node.properties.start_char}–${node.properties.end_char}`,
                  ],
                  ["Paper ID", node.properties.paper_id],
                  ["Run ID", node.properties.run_id],
                ]}
              />
            </>
          )}

          {node.label === "ExtractionRun" && (
            <Metadata
              items={[
                ["Mode", node.properties.mode],
                ["Model", node.properties.model],
                ["Prompt", node.properties.prompt_version],
                ["Ontology", node.properties.ontology_version],
                ["Schema", node.properties.schema_version],
                ["Accepted", node.properties.accepted_count],
                ["Rejected", node.properties.rejected_count],
                ["Started", node.properties.started_at],
                ["Completed", node.properties.completed_at],
                ["Paper ID", node.properties.paper_id],
                ["Run ID", node.properties.run_id],
              ]}
            />
          )}
        </article>
      )}
    </aside>
  );
}
