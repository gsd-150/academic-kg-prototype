import type {
  ExtractionMode,
  ExtractionRunSummary,
  FindingDetail,
  GraphEdge,
  GraphNode,
  GraphQuery,
  GraphSlice,
  Paper,
  ResearchExtraction,
} from "./types";
import { effectiveEdgeId } from "./graph";

const DEFAULT_API_BASE_URL = "http://localhost:8000";
const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim();
const API_BASE_URL = (configuredBaseUrl || DEFAULT_API_BASE_URL).replace(
  /\/+$/,
  "",
);
const NODE_LABELS = new Set([
  "Paper",
  "ResearchProblem",
  "Method",
  "Dataset",
  "Metric",
  "Finding",
  "EvidenceSpan",
  "ExtractionRun",
]);
const GRAPH_RELATIONS = new Set([
  "EXTRACTED",
  "ACCEPTED",
  "SUPPORTED_BY",
  "INVESTIGATES",
  "USES_METHOD",
  "EVALUATED_ON",
  "USES_METRIC",
  "REPORTS",
  "HAS_METRIC",
  "COMPARES_WITH",
]);
const EXTRACTION_MODES = new Set([
  "rule",
  "unconstrained_llm",
  "ontology_llm",
  "mock",
]);
const FINDING_DIRECTIONS = new Set([
  "increase",
  "decrease",
  "outperforms",
  "equivalent",
  "mixed",
  "not_reported",
]);

type ApiErrorCategory =
  | "unavailable"
  | "invalid_response"
  | "papers"
  | "import"
  | "extraction"
  | "graph"
  | "findings"
  | "run";

const PUBLIC_ERROR_MESSAGES: Record<ApiErrorCategory, string> = {
  unavailable: "The API is unavailable. Check that the backend is running.",
  invalid_response: "The server returned an invalid response.",
  papers: "Unable to load papers. Please try again.",
  import: "Unable to load sample papers. Please try again.",
  extraction: "Unable to run extraction. Please try again.",
  graph: "Unable to load graph data. Please try again.",
  findings: "Unable to load paper findings. Please try again.",
  run: "Unable to load exact evidence. Please try again.",
};

export class ApiError extends Error {
  readonly status: number;
  readonly category: ApiErrorCategory;
  readonly detail: string;

  constructor(status: number, category: ApiErrorCategory) {
    const detail = PUBLIC_ERROR_MESSAGES[category];
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.category = category;
    this.detail = detail;
  }
}

async function request<T>(
  path: string,
  validate: (payload: unknown) => payload is T,
  errorCategory: Exclude<ApiErrorCategory, "unavailable" | "invalid_response">,
  init?: RequestInit,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
    });
  } catch {
    throw new ApiError(0, "unavailable");
  }

  const contentType = response.headers.get("content-type") ?? "";
  const isJson = contentType.includes("application/json");
  let payload: unknown;
  if (response.status !== 204) {
    if (isJson) {
      try {
        payload = await response.json();
      } catch {
        payload = undefined;
      }
    } else {
      await response.text();
    }
  }

  if (!response.ok) {
    throw new ApiError(response.status, errorCategory);
  }
  if (response.status === 204 || !isJson || !validate(payload)) {
    throw new ApiError(response.status, "invalid_response");
  }
  return payload;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value);
}

function isNonNegativeInteger(value: unknown): value is number {
  return isInteger(value) && value >= 0;
}

function isPaper(value: unknown): value is Paper {
  return (
    isRecord(value) &&
    typeof value.paper_id === "string" &&
    typeof value.title === "string" &&
    typeof value.abstract === "string" &&
    typeof value.source === "string" &&
    isNullableString(value.doi) &&
    (value.year === null || Number.isInteger(value.year)) &&
    isNullableString(value.source_url)
  );
}

function isEvidence(
  value: unknown,
): value is FindingDetail["evidence"][number] {
  return (
    isRecord(value) &&
    typeof value.sentence_text === "string" &&
    isInteger(value.sentence_index) &&
    value.sentence_index >= 0 &&
    isInteger(value.start_char) &&
    value.start_char >= 0 &&
    isInteger(value.end_char) &&
    value.end_char > value.start_char
  );
}

function isEntityProperties(
  value: unknown,
  label: string,
): value is GraphNode["properties"] {
  return (
    isRecord(value) &&
    value.entity_type === label &&
    typeof value.canonical_name === "string" &&
    !("paper_id" in value) &&
    !("entity_id" in value) &&
    !("mention" in value) &&
    !("run_id" in value)
  );
}

function isFindingProperties(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.paper_id === "string" &&
    typeof value.finding_id === "string" &&
    typeof value.claim_text === "string" &&
    isFiniteNumber(value.confidence) &&
    value.confidence >= 0 &&
    value.confidence <= 1 &&
    typeof value.run_id === "string" &&
    (value.direction === null ||
      (typeof value.direction === "string" &&
        FINDING_DIRECTIONS.has(value.direction))) &&
    isNullableString(value.value) &&
    isNullableString(value.unit) &&
    isNullableString(value.compared_with) &&
    isNullableString(value.metric_id)
  );
}

function isEvidenceProperties(value: unknown): boolean {
  return (
    isEvidence(value) &&
    isRecord(value) &&
    value.sentence_index >= 0 &&
    value.start_char >= 0 &&
    typeof value.paper_id === "string" &&
    typeof value.run_id === "string"
  );
}

function isExtractionRunProperties(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.paper_id === "string" &&
    typeof value.run_id === "string" &&
    typeof value.mode === "string" &&
    EXTRACTION_MODES.has(value.mode) &&
    typeof value.model === "string" &&
    typeof value.prompt_version === "string" &&
    typeof value.ontology_version === "string" &&
    typeof value.schema_version === "string" &&
    typeof value.started_at === "string" &&
    typeof value.completed_at === "string" &&
    isNonNegativeInteger(value.accepted_count) &&
    isNonNegativeInteger(value.rejected_count) &&
    !("provider_metadata_json" in value) &&
    !("rejected_assertions_json" in value) &&
    !("raw_response" in value)
  );
}

function isGraphNode(value: unknown): value is GraphNode {
  if (
    !isRecord(value) ||
    typeof value.id !== "string" ||
    typeof value.label !== "string" ||
    !NODE_LABELS.has(value.label)
  ) {
    return false;
  }
  if (value.label === "Paper") {
    return isPaper(value.properties);
  }
  if (
    value.label === "ResearchProblem" ||
    value.label === "Method" ||
    value.label === "Dataset" ||
    value.label === "Metric"
  ) {
    return isEntityProperties(value.properties, value.label);
  }
  if (value.label === "Finding") {
    return isFindingProperties(value.properties);
  }
  if (value.label === "EvidenceSpan") {
    return isEvidenceProperties(value.properties);
  }
  return isExtractionRunProperties(value.properties);
}

function isFinding(value: unknown): value is FindingDetail {
  return (
    isRecord(value) &&
    typeof value.finding_id === "string" &&
    typeof value.claim_text === "string" &&
    (value.direction === null ||
      (typeof value.direction === "string" &&
        FINDING_DIRECTIONS.has(value.direction))) &&
    isNullableString(value.value) &&
    isNullableString(value.unit) &&
    isNullableString(value.compared_with) &&
    isNullableString(value.metric_id) &&
    Array.isArray(value.evidence) &&
    value.evidence.length > 0 &&
    value.evidence.every(isEvidence) &&
    isFiniteNumber(value.confidence) &&
    value.confidence >= 0 &&
    value.confidence <= 1
  );
}

function isGraphEdge(value: unknown): value is GraphEdge {
  return (
    isRecord(value) &&
    (value.id === undefined || typeof value.id === "string") &&
    typeof value.source === "string" &&
    typeof value.relation === "string" &&
    GRAPH_RELATIONS.has(value.relation) &&
    typeof value.target === "string" &&
    isRecord(value.properties)
  );
}

function isGraphSlice(value: unknown): value is GraphSlice {
  if (
    !isRecord(value) ||
    !Array.isArray(value.nodes) ||
    !value.nodes.every(isGraphNode) ||
    !Array.isArray(value.edges) ||
    !value.edges.every(isGraphEdge)
  ) {
    return false;
  }
  const nodeIds = new Set(value.nodes.map((node) => node.id));
  const effectiveEdgeIds = value.edges.map(effectiveEdgeId);
  return (
    nodeIds.size === value.nodes.length &&
    new Set(effectiveEdgeIds).size === effectiveEdgeIds.length &&
    effectiveEdgeIds.every((edgeId) => !nodeIds.has(edgeId)) &&
    value.edges.every(
      (edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target),
    )
  );
}

function isExtractionSummary(
  value: unknown,
): value is ExtractionRunSummary {
  return (
    isRecord(value) &&
    typeof value.run_id === "string" &&
    value.status === "completed" &&
    isNonNegativeInteger(value.accepted_count) &&
    isNonNegativeInteger(value.rejected_count)
  );
}

function isResearchEntity(
  value: unknown,
  expectedType: string,
): boolean {
  return (
    isRecord(value) &&
    typeof value.entity_id === "string" &&
    value.entity_type === expectedType &&
    typeof value.mention === "string" &&
    typeof value.canonical_name === "string" &&
    Array.isArray(value.evidence) &&
    value.evidence.length > 0 &&
    value.evidence.every(isEvidence)
  );
}

function isExtractionRun(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.run_id === "string" &&
    typeof value.mode === "string" &&
    EXTRACTION_MODES.has(value.mode) &&
    typeof value.model === "string" &&
    typeof value.prompt_version === "string" &&
    typeof value.ontology_version === "string" &&
    typeof value.schema_version === "string" &&
    typeof value.started_at === "string" &&
    typeof value.completed_at === "string"
  );
}

function isResearchExtraction(value: unknown): value is ResearchExtraction {
  return (
    isRecord(value) &&
    typeof value.paper_id === "string" &&
    Array.isArray(value.research_problems) &&
    value.research_problems.every((item) =>
      isResearchEntity(item, "ResearchProblem"),
    ) &&
    Array.isArray(value.methods) &&
    value.methods.every((item) => isResearchEntity(item, "Method")) &&
    Array.isArray(value.datasets) &&
    value.datasets.every((item) => isResearchEntity(item, "Dataset")) &&
    Array.isArray(value.metrics) &&
    value.metrics.every((item) => isResearchEntity(item, "Metric")) &&
    Array.isArray(value.findings) &&
    value.findings.every(isFinding) &&
    isExtractionRun(value.run) &&
    isNonNegativeInteger(value.rejected_count) &&
    !("rejected_assertions" in value) &&
    !("raw_response" in value) &&
    !("provider_metadata" in value)
  );
}

function isArrayOf<T>(
  validator: (value: unknown) => value is T,
): (value: unknown) => value is T[] {
  return (value): value is T[] =>
    Array.isArray(value) && value.every(validator);
}

function graphQueryString(query: GraphQuery): string {
  const parameters = new URLSearchParams();
  query.paperIds?.forEach((paperId) =>
    parameters.append("paper_ids", paperId),
  );
  query.entityTypes?.forEach((entityType) =>
    parameters.append("entity_types", entityType),
  );
  if (query.minConfidence !== undefined) {
    parameters.set("min_confidence", String(query.minConfidence));
  }
  parameters.set("limit", String(query.limit ?? 500));
  return parameters.toString();
}

export function listPapers(): Promise<Paper[]> {
  return request("/papers", isArrayOf(isPaper), "papers");
}

export function importSamplePapers(): Promise<Paper[]> {
  return request("/papers/import-sample", isArrayOf(isPaper), "import", {
    method: "POST",
  });
}

export function runExtraction(
  mode: ExtractionMode,
  paperIds?: string[],
): Promise<ExtractionRunSummary> {
  return request(
    "/extractions/run",
    isExtractionSummary,
    "extraction",
    {
      method: "POST",
      body: JSON.stringify({
        mode,
        ...(paperIds === undefined ? {} : { paper_ids: paperIds }),
      }),
    },
  );
}

export function getGraph(query: GraphQuery = {}): Promise<GraphSlice> {
  return request(`/graph?${graphQueryString(query)}`, isGraphSlice, "graph");
}

export function getPaperFindings(paperId: string): Promise<FindingDetail[]> {
  return request(
    `/papers/${encodeURIComponent(paperId)}/findings`,
    isArrayOf(isFinding),
    "findings",
  );
}

export function getExtractionRun(
  runId: string,
): Promise<ResearchExtraction[]> {
  return request(
    `/extractions/${encodeURIComponent(runId)}`,
    isArrayOf(isResearchExtraction),
    "run",
  );
}
