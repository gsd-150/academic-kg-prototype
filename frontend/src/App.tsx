import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  getExtractionRun,
  getGraph,
  importSamplePapers,
  runExtraction,
} from "./api";
import ComparisonTable from "./components/ComparisonTable";
import DetailPanel from "./components/DetailPanel";
import FilterPanel from "./components/FilterPanel";
import GraphView from "./components/GraphView";
import { filterGraph } from "./graph";
import type {
  ExtractionMode,
  ExtractionRun,
  ExtractionRunSummary,
  FindingDetail,
  GraphFilters,
  GraphNode,
  GraphSlice,
  Paper,
} from "./types";

const EMPTY_GRAPH: GraphSlice = { nodes: [], edges: [] };
const INITIAL_FILTERS: GraphFilters = {
  paperIds: [],
  entityTypes: [],
  extractionModes: [],
  minConfidence: 0,
  paperSearch: "",
  year: null,
};

type BusyState = "import" | "extract" | "graph" | null;
type RetryKind = "import" | "extract" | "graph";

interface AppError {
  message: string;
  retry: RetryKind;
}

interface SelectedFindingContext {
  finding: FindingDetail;
  run: ExtractionRun;
}

function publicError(_error: unknown, fallback: string): string {
  return `${fallback} Please try again.`;
}

function firstPreferredNode(graph: GraphSlice): GraphNode | undefined {
  return (
    graph.nodes.find((node) => node.label === "Finding") ?? graph.nodes[0]
  );
}

export default function App() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [graph, setGraph] = useState<GraphSlice>(EMPTY_GRAPH);
  const [filters, setFilters] = useState<GraphFilters>(INITIAL_FILTERS);
  const [mode, setMode] = useState<ExtractionMode>("mock");
  const [runSummary, setRunSummary] =
    useState<ExtractionRunSummary | null>(null);
  const [pendingRunSummary, setPendingRunSummary] =
    useState<ExtractionRunSummary | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [comparisonPaperId, setComparisonPaperId] =
    useState<string | null>(null);
  const [selectedFindingContext, setSelectedFindingContext] =
    useState<SelectedFindingContext | null>(null);
  const [findingLoading, setFindingLoading] = useState(false);
  const [findingError, setFindingError] = useState<string | null>(null);
  const findingRequestVersion = useRef(0);
  const [busy, setBusy] = useState<BusyState>(null);
  const [error, setError] = useState<AppError | null>(null);

  const filteredGraph = useMemo(
    () => filterGraph(graph, filters),
    [filters, graph],
  );
  const selectedNode =
    filteredGraph.nodes.find((node) => node.id === selectedNodeId) ?? null;
  const linkedEvidenceNodes = useMemo(() => {
    if (!selectedNode || selectedNode.label !== "Finding") {
      return [];
    }
    const evidenceIds = new Set(
      filteredGraph.edges
        .filter(
          (edge) =>
            edge.source === selectedNode.id &&
            edge.relation === "SUPPORTED_BY",
        )
        .map((edge) => edge.target),
    );
    return filteredGraph.nodes.filter(
      (
        node,
      ): node is Extract<GraphNode, { label: "EvidenceSpan" }> =>
        node.label === "EvidenceSpan" && evidenceIds.has(node.id),
    );
  }, [filteredGraph, selectedNode]);
  const selectedFindingRunNode =
    selectedNode?.label === "Finding"
      ? filteredGraph.nodes.find(
          (
            node,
          ): node is Extract<GraphNode, { label: "ExtractionRun" }> =>
            node.label === "ExtractionRun" &&
            node.properties.paper_id === selectedNode.properties.paper_id &&
            node.properties.run_id === selectedNode.properties.run_id,
        ) ?? null
      : null;

  useEffect(() => {
    if (
      selectedNodeId &&
      filteredGraph.nodes.some((node) => node.id === selectedNodeId)
    ) {
      return;
    }
    setSelectedNodeId(firstPreferredNode(filteredGraph)?.id ?? null);
  }, [filteredGraph, selectedNodeId]);

  const loadFinding = useCallback(async (node: GraphNode | null) => {
    const requestVersion = ++findingRequestVersion.current;
    if (!node || node.label !== "Finding") {
      setSelectedFindingContext(null);
      setFindingError(null);
      setFindingLoading(false);
      return;
    }
    setFindingLoading(true);
    setFindingError(null);
    setSelectedFindingContext(null);
    try {
      const extractions = await getExtractionRun(node.properties.run_id);
      if (requestVersion === findingRequestVersion.current) {
        const extraction = extractions.find(
          (item) =>
            item.paper_id === node.properties.paper_id &&
            item.run.run_id === node.properties.run_id,
        );
        const finding = extraction?.findings.find(
          (item) => item.finding_id === node.properties.finding_id,
        );
        setSelectedFindingContext(
          extraction && finding
            ? { finding, run: extraction.run }
            : null,
        );
      }
    } catch (requestError) {
      if (requestVersion === findingRequestVersion.current) {
        setFindingError(
          publicError(requestError, "Unable to load exact evidence."),
        );
      }
    } finally {
      if (requestVersion === findingRequestVersion.current) {
        setFindingLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadFinding(selectedNode);
    return () => {
      findingRequestVersion.current += 1;
    };
  }, [loadFinding, selectedNode]);

  const loadBoundedGraph = useCallback(async (
    completedSummary?: ExtractionRunSummary,
  ) => {
    setBusy("graph");
    setError(null);
    try {
      const loadedGraph = await getGraph({ limit: 500 });
      setGraph(loadedGraph);
      setSelectedNodeId(firstPreferredNode(loadedGraph)?.id ?? null);
      if (completedSummary) {
        setRunSummary(completedSummary);
        setPendingRunSummary(null);
      }
    } catch (requestError) {
      setGraph(EMPTY_GRAPH);
      setSelectedNodeId(null);
      setRunSummary(null);
      setError({
        message: publicError(
          requestError,
          "Unable to load graph data.",
        ),
        retry: "graph",
      });
    } finally {
      setBusy(null);
    }
  }, []);

  const importSamples = useCallback(async () => {
    setBusy("import");
    setError(null);
    try {
      const imported = await importSamplePapers();
      setPapers(imported);
      setGraph(EMPTY_GRAPH);
      setFilters(INITIAL_FILTERS);
      setRunSummary(null);
      setPendingRunSummary(null);
      setSelectedNodeId(null);
      setComparisonPaperId(null);
    } catch (requestError) {
      setError({
        message: publicError(
          requestError,
          "Unable to load sample papers.",
        ),
        retry: "import",
      });
    } finally {
      setBusy(null);
    }
  }, []);

  const extract = useCallback(async () => {
    setBusy("extract");
    setError(null);
    setGraph(EMPTY_GRAPH);
    setSelectedNodeId(null);
    setRunSummary(null);
    setPendingRunSummary(null);
    try {
      const summary = await runExtraction(mode, undefined);
      setPendingRunSummary(summary);
      await loadBoundedGraph(summary);
    } catch (requestError) {
      setError({
        message: publicError(
          requestError,
          "Unable to run extraction.",
        ),
        retry: "extract",
      });
    } finally {
      setBusy(null);
    }
  }, [loadBoundedGraph, mode]);

  const handleRetry = useCallback(() => {
    if (!error) {
      return;
    }
    if (error.retry === "import") {
      void importSamples();
    } else if (error.retry === "extract") {
      void extract();
    } else {
      void loadBoundedGraph(pendingRunSummary ?? undefined);
    }
  }, [
    error,
    extract,
    importSamples,
    loadBoundedGraph,
    pendingRunSummary,
  ]);

  const handleSelect = useCallback(
    (nodeId: string) => {
      setSelectedNodeId(nodeId);
      const node = filteredGraph.nodes.find((item) => item.id === nodeId);
      if (node?.label === "Paper") {
        setComparisonPaperId(node.properties.paper_id);
      }
    },
    [filteredGraph.nodes],
  );

  function handleFiltersChange(nextFilters: GraphFilters) {
    setFilters(nextFilters);
    setComparisonPaperId(
      nextFilters.paperIds.length === 1 ? nextFilters.paperIds[0] : null,
    );
  }

  const progressMessage =
    busy === "import"
      ? "Loading sample papers…"
      : busy === "extract"
        ? "Running extraction…"
        : busy === "graph"
          ? "Loading a bounded graph slice…"
          : null;

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand-block">
          <p className="eyebrow">ACADEMIC KG / EVIDENCE GRAPH</p>
          <h1>Academic Evidence Graph</h1>
          <p>
            Trace research claims to exact abstract evidence and compare
            methods, datasets, and metrics across papers.
          </p>
          <p>
            <a href="/kg-v2-review.html" target="_blank" rel="noreferrer">
              KG v2: inspect experiment candidates and source evidence
            </a>
          </p>
          <p>
            <a href="/kg-v2-lexicon-review.html" target="_blank" rel="noreferrer">
              KG v2: review lexicon additions
            </a>
          </p>
        </div>
        <div className="workflow-controls" aria-label="Extraction workflow">
          <button
            type="button"
            className="secondary-button"
            onClick={() => void importSamples()}
            disabled={busy !== null}
          >
            Load sample data
          </button>
          <div className="mode-field">
            <span id="extraction-mode-label">Extraction mode</span>
            <div className="mode-options" role="group" aria-labelledby="extraction-mode-label">
              {([
                ["mock", "Mock (offline)"],
                ["rule", "Rule baseline"],
                ["ontology_llm", "Ontology LLM"],
                ["unconstrained_llm", "Unconstrained LLM"],
              ] as const).map(([value, label]) => (
                <button key={value} type="button" aria-pressed={mode === value}
                  onClick={() => setMode(value)} disabled={busy !== null}>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <button
            type="button"
            className="primary-button"
            onClick={() => void extract()}
            disabled={papers.length === 0 || busy !== null}
          >
            Run extraction
          </button>
        </div>
      </header>

      <section className="workflow-status" aria-live="polite">
        {progressMessage ? (
          <p role="status">
            <span className="spinner" aria-hidden="true" />
            {progressMessage}
          </p>
        ) : runSummary ? (
          <p>
            Run <code>{runSummary.run_id}</code> completed ·{" "}
            {runSummary.accepted_count} accepted ·{" "}
            {runSummary.rejected_count} rejected
          </p>
        ) : papers.length > 0 ? (
          <p>
            {papers.length} sample {papers.length === 1 ? "paper" : "papers"}{" "}
            loaded. Choose mock mode and run extraction.
          </p>
        ) : (
          <p>
            <strong>Load sample data to begin.</strong> No credentials or
            network access are needed for mock extraction.
          </p>
        )}
      </section>

      {error && (
        <div className="error-banner" role="alert">
          <div>
            <strong>Request interrupted</strong>
            <p>{error.message}</p>
          </div>
          <button type="button" onClick={handleRetry}>
            Retry
          </button>
        </div>
      )}

      <main className="workspace-grid">
        <FilterPanel
          papers={papers}
          filters={filters}
          onChange={handleFiltersChange}
        />
        <GraphView
          graph={filteredGraph}
          selectedNodeId={selectedNodeId}
          highlightedEvidenceNodeIds={linkedEvidenceNodes.map(
            (node) => node.id,
          )}
          onSelect={handleSelect}
        />
        <DetailPanel
          node={selectedNode}
          finding={selectedFindingContext?.finding ?? null}
          findingRun={selectedFindingContext?.run ?? null}
          findingRunCounts={
            selectedFindingRunNode
              ? {
                  accepted: selectedFindingRunNode.properties.accepted_count,
                  rejected: selectedFindingRunNode.properties.rejected_count,
                }
              : null
          }
          linkedEvidence={linkedEvidenceNodes}
          loadingFinding={findingLoading}
          findingError={findingError}
          onRetryFinding={() => {
            if (selectedNode) {
              void loadFinding(selectedNode);
            }
          }}
        />
      </main>

      <ComparisonTable
        graph={filteredGraph}
        selectedPaperId={comparisonPaperId}
        onClearPaper={() => setComparisonPaperId(null)}
      />
    </div>
  );
}
