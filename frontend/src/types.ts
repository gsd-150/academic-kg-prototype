export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export type NodeLabel =
  | "Paper"
  | "ResearchProblem"
  | "Method"
  | "Dataset"
  | "Metric"
  | "Finding"
  | "EvidenceSpan"
  | "ExtractionRun";

export type EntityType = "ResearchProblem" | "Method" | "Dataset" | "Metric";

export type ExtractionMode =
  | "rule"
  | "unconstrained_llm"
  | "ontology_llm"
  | "mock";

export type GraphRelation =
  | "EXTRACTED"
  | "ACCEPTED"
  | "SUPPORTED_BY"
  | "INVESTIGATES"
  | "USES_METHOD"
  | "EVALUATED_ON"
  | "USES_METRIC"
  | "REPORTS"
  | "HAS_METRIC"
  | "COMPARES_WITH";

export interface Paper {
  paper_id: string;
  title: string;
  abstract: string;
  source: string;
  doi: string | null;
  year: number | null;
  source_url: string | null;
}

export interface ResearchEntityProperties {
  entity_type: EntityType;
  canonical_name: string;
}

export type FindingDirection =
  | "increase"
  | "decrease"
  | "outperforms"
  | "equivalent"
  | "mixed"
  | "not_reported";

export interface FindingProperties {
  paper_id: string;
  finding_id: string;
  claim_text: string;
  confidence: number;
  run_id: string;
  direction: FindingDirection | null;
  value: string | null;
  unit: string | null;
  compared_with: string | null;
  metric_id: string | null;
}

export interface EvidenceSpan {
  sentence_text: string;
  sentence_index: number;
  start_char: number;
  end_char: number;
}

export interface EvidenceSpanProperties extends EvidenceSpan {
  paper_id: string;
  run_id: string;
}

export interface ExtractionRunProperties {
  paper_id: string;
  run_id: string;
  mode: ExtractionMode;
  model: string;
  prompt_version: string;
  ontology_version: string;
  schema_version: string;
  started_at: string;
  completed_at: string;
  accepted_count: number;
  rejected_count: number;
}

export interface GraphNodeByLabel {
  Paper: Paper;
  ResearchProblem: ResearchEntityProperties;
  Method: ResearchEntityProperties;
  Dataset: ResearchEntityProperties;
  Metric: ResearchEntityProperties;
  Finding: FindingProperties;
  EvidenceSpan: EvidenceSpanProperties;
  ExtractionRun: ExtractionRunProperties;
}

export type GraphNode = {
  [Label in NodeLabel]: {
    id: string;
    label: Label;
    properties: GraphNodeByLabel[Label];
  };
}[NodeLabel];

export interface GraphEdge {
  /**
   * The FastAPI graph response does not require an edge ID. Tests and local
   * fixtures may provide one; the UI otherwise derives a stable ID.
   */
  id?: string;
  source: string;
  relation: GraphRelation;
  target: string;
  properties: Record<string, JsonValue>;
}

export interface GraphSlice {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface FindingDetail {
  finding_id: string;
  claim_text: string;
  direction: FindingDirection | null;
  value: string | null;
  unit: string | null;
  compared_with: string | null;
  metric_id: string | null;
  evidence: EvidenceSpan[];
  confidence: number;
}

export interface ResearchEntityDetail {
  entity_id: string;
  entity_type: EntityType;
  mention: string;
  canonical_name: string;
  evidence: EvidenceSpan[];
}

export interface ExtractionRun {
  run_id: string;
  mode: ExtractionMode;
  model: string;
  prompt_version: string;
  ontology_version: string;
  schema_version: string;
  started_at: string;
  completed_at: string;
}

export interface ResearchExtraction {
  paper_id: string;
  research_problems: ResearchEntityDetail[];
  methods: ResearchEntityDetail[];
  datasets: ResearchEntityDetail[];
  metrics: ResearchEntityDetail[];
  findings: FindingDetail[];
  run: ExtractionRun;
  rejected_count: number;
}

export interface ExtractionRunSummary {
  run_id: string;
  status: "completed";
  accepted_count: number;
  rejected_count: number;
}

export interface GraphFilters {
  paperIds: string[];
  entityTypes: EntityType[];
  extractionModes: ExtractionMode[];
  minConfidence: number;
  paperSearch: string;
  year: number | null;
}

export interface GraphQuery {
  paperIds?: string[];
  entityTypes?: EntityType[];
  minConfidence?: number;
  limit?: number;
}
