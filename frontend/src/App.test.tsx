import "@testing-library/jest-dom/vitest";

import {
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import type {
  ExtractionRunSummary,
  FindingDetail,
  GraphSlice,
  Paper,
} from "./types";

const apiMocks = vi.hoisted(() => ({
  getExtractionRun: vi.fn(),
  getGraph: vi.fn(),
  getPaperFindings: vi.fn(),
  importSamplePapers: vi.fn(),
  runExtraction: vi.fn(),
}));

const cytoscapeMocks = vi.hoisted(() => {
  const collection = {
    addClass: vi.fn(),
    removeClass: vi.fn(),
    select: vi.fn(),
    unselect: vi.fn(),
  };
  const instance = {
    destroy: vi.fn(),
    elements: vi.fn(() => collection),
    getElementById: vi.fn(() => collection),
    off: vi.fn(),
    on: vi.fn(),
  };
  return {
    collection,
    factory: vi.fn(() => instance),
    instance,
  };
});

vi.mock("./api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./api")>()),
  getExtractionRun: apiMocks.getExtractionRun,
  getGraph: apiMocks.getGraph,
  getPaperFindings: apiMocks.getPaperFindings,
  importSamplePapers: apiMocks.importSamplePapers,
  runExtraction: apiMocks.runExtraction,
}));

vi.mock("cytoscape", () => ({
  default: cytoscapeMocks.factory,
}));

const papers: Paper[] = [
  {
    paper_id: "sample-001",
    title: "Ontology-Guided Scientific Relation Extraction",
    abstract: "We introduce a method. It improves F1.",
    source: "sample",
    doi: null,
    year: 2024,
    source_url: null,
  },
  {
    paper_id: "sample-002",
    title: "A Second Sample Paper",
    abstract: "A comparison paper without visible graph data.",
    source: "sample",
    doi: null,
    year: 2023,
    source_url: null,
  },
];

const graph: GraphSlice = {
  nodes: [
    {
      id: "paper:sample-001",
      label: "Paper",
      properties: papers[0],
    },
    {
      id: "sample-001|run:run-1|method:method-1",
      label: "Method",
      properties: {
        entity_type: "Method",
        canonical_name: "ontology guided method",
      },
    },
    {
      id: "sample-001|run:run-1|finding:finding-1",
      label: "Finding",
      properties: {
        paper_id: "sample-001",
        finding_id: "finding-1",
        claim_text: "It improves F1 by 4.2 points.",
        confidence: 1,
        run_id: "run-1",
        direction: "increase",
        value: "4.2",
        unit: "points",
        compared_with: null,
        metric_id: null,
      },
    },
    {
      id: "sample-001|run:run-1|evidence:sample-001:1",
      label: "EvidenceSpan",
      properties: {
        paper_id: "sample-001",
        run_id: "run-1",
        sentence_text: "It improves F1 by 4.2 points over a lexical baseline.",
        sentence_index: 1,
        start_char: 71,
        end_char: 126,
      },
    },
    {
      id: "sample-001|run:run-1|evidence:sample-001:0",
      label: "EvidenceSpan",
      properties: {
        paper_id: "sample-001",
        run_id: "run-1",
        sentence_text: "We introduce a method.",
        sentence_index: 0,
        start_char: 0,
        end_char: 22,
      },
    },
  ],
  edges: [
    {
      source: "paper:sample-001",
      relation: "USES_METHOD",
      target: "sample-001|run:run-1|method:method-1",
      properties: {},
    },
    {
      source: "paper:sample-001",
      relation: "REPORTS",
      target: "sample-001|run:run-1|finding:finding-1",
      properties: {},
    },
    {
      source: "sample-001|run:run-1|finding:finding-1",
      relation: "SUPPORTED_BY",
      target: "sample-001|run:run-1|evidence:sample-001:1",
      properties: {},
    },
    {
      source: "sample-001|run:run-1|finding:finding-1",
      relation: "SUPPORTED_BY",
      target: "sample-001|run:run-1|evidence:sample-001:0",
      properties: {},
    },
  ],
};

const runSummary: ExtractionRunSummary = {
  run_id: "run-1",
  status: "completed",
  accepted_count: 3,
  rejected_count: 0,
};

const findings: FindingDetail[] = [
  {
    finding_id: "finding-1",
    claim_text: "It improves F1 by 4.2 points.",
    direction: "increase",
    value: "4.2",
    unit: "points",
    compared_with: null,
    metric_id: null,
    evidence: [
      {
        sentence_text: "We introduce a method.",
        sentence_index: 0,
        start_char: 0,
        end_char: 22,
      },
      {
        sentence_text:
          "It improves F1 by 4.2 points over a lexical baseline.",
        sentence_index: 1,
        start_char: 71,
        end_char: 126,
      },
    ],
    confidence: 1,
  },
];

const extractionRun = {
  paper_id: "sample-001",
  research_problems: [],
  methods: [],
  datasets: [],
  metrics: [],
  findings,
  run: {
    run_id: "run-1",
    mode: "mock",
    model: "deterministic-mock",
    prompt_version: "mock-v1",
    ontology_version: "academic-kg-v1",
    schema_version: "research-extraction-v1",
    started_at: "2026-07-30T00:00:00Z",
    completed_at: "2026-07-30T00:00:01Z",
  },
  rejected_count: 0,
};

describe("App", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.importSamplePapers.mockResolvedValue(papers);
    apiMocks.runExtraction.mockResolvedValue(runSummary);
    apiMocks.getGraph.mockResolvedValue(graph);
    apiMocks.getPaperFindings.mockResolvedValue(findings);
    apiMocks.getExtractionRun.mockResolvedValue([extractionRun]);
  });

  afterEach(() => {
    cleanup();
  });

  it("runs the complete offline sample workflow and shows evidence", async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(
      screen.getByText(/Load sample data to begin/i),
    ).toBeInTheDocument();
    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );

    expect(
      await screen.findByText(
        "Ontology-Guided Scientific Relation Extraction",
      ),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /mock \(offline\)/i }));
    await user.click(
      screen.getByRole("button", { name: /run extraction/i }),
    );

    expect(await screen.findByText("5 nodes · 4 relationships")).toBeVisible();
    expect(
      screen.getAllByText("It improves F1 by 4.2 points.").length,
    ).toBeGreaterThan(0);
    expect(
      await screen.findByText(
        "It improves F1 by 4.2 points over a lexical baseline.",
      ),
    ).toBeVisible();
    expect(await screen.findByText("We introduce a method.")).toBeVisible();
    expect(
      screen.getByRole("table", { name: /cross-paper comparison/i }),
    ).toBeVisible();
    expect(
      screen.getByRole("button", {
        name: /Finding: It improves F1 by 4.2 points/i,
      }),
    ).toHaveAttribute("aria-pressed", "true");
    expect(apiMocks.runExtraction).toHaveBeenCalledWith("mock", undefined);
    expect(apiMocks.getExtractionRun).toHaveBeenCalledWith("run-1");
    expect(cytoscapeMocks.instance.getElementById).toHaveBeenCalledWith(
      "sample-001|run:run-1|evidence:sample-001:1",
    );
    expect(cytoscapeMocks.instance.getElementById).toHaveBeenCalledWith(
      "sample-001|run:run-1|evidence:sample-001:0",
    );

    await user.click(
      screen.getByRole("button", { name: /focus on selected neighborhood/i }),
    );
    expect(await screen.findByText("4 nodes · 3 relationships")).toBeVisible();
    await user.click(screen.getByRole("button", { name: /show full graph/i }));
    expect(await screen.findByText("5 nodes · 4 relationships")).toBeVisible();
  });

  it("shows a safe graph error and retries the bounded request", async () => {
    const user = userEvent.setup();
    apiMocks.getGraph
      .mockRejectedValueOnce(
        new Error(
          "postgres://researcher:secret@internal-host token=provider-secret",
        ),
      )
      .mockResolvedValueOnce(graph);
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /run extraction/i }),
    );

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(
      "Unable to load graph data. Please try again.",
    );
    expect(alert).not.toHaveTextContent("secret");
    expect(alert).not.toHaveTextContent("token");

    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() =>
      expect(
        screen.getByText("5 nodes · 4 relationships"),
      ).toBeVisible(),
    );
    expect(apiMocks.getGraph).toHaveBeenCalledTimes(2);
  });

  it("destroys the Cytoscape instance when the graph view unmounts", async () => {
    const user = userEvent.setup();
    const { unmount } = render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /run extraction/i }),
    );
    await screen.findByText("5 nodes · 4 relationships");

    unmount();

    expect(cytoscapeMocks.instance.destroy).toHaveBeenCalled();
  });

  it("shows a visible loading state while sample papers are pending", async () => {
    const user = userEvent.setup();
    let resolveImport: ((value: Paper[]) => void) | undefined;
    apiMocks.importSamplePapers.mockReturnValue(
      new Promise<Paper[]>((resolve) => {
        resolveImport = resolve;
      }),
    );
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    expect(screen.getByText("Loading sample papers…")).toHaveAttribute(
      "role",
      "status",
    );

    resolveImport?.(papers);
    expect(
      await screen.findByText(
        "Ontology-Guided Scientific Relation Extraction",
      ),
    ).toBeVisible();
  });

  it("loads finding evidence by run, paper, and finding identity", async () => {
    const user = userEvent.setup();
    const historicalGraph: GraphSlice = {
      nodes: [
        ...graph.nodes,
        {
          id: "sample-001|run:run-1",
          label: "ExtractionRun",
          properties: {
            paper_id: "sample-001",
            run_id: "run-1",
            mode: "mock",
            model: "deterministic-mock",
            prompt_version: "mock-v1",
            ontology_version: "academic-kg-v1",
            schema_version: "research-extraction-v1",
            started_at: "2026-07-30T00:00:00Z",
            completed_at: "2026-07-30T00:00:01Z",
            accepted_count: 1,
            rejected_count: 0,
          },
        },
        {
          id: "sample-001|run:run-old",
          label: "ExtractionRun",
          properties: {
            paper_id: "sample-001",
            run_id: "run-old",
            mode: "rule",
            model: "historical-rule-engine",
            prompt_version: "rules-v2",
            ontology_version: "academic-kg-v1",
            schema_version: "research-extraction-v1",
            started_at: "2026-07-29T00:00:00Z",
            completed_at: "2026-07-29T00:00:01Z",
            accepted_count: 1,
            rejected_count: 0,
          },
        },
        {
          id: "sample-001|run:run-old|finding:finding-1",
          label: "Finding",
          properties: {
            paper_id: "sample-001",
            finding_id: "finding-1",
            claim_text: "Old run claim.",
            confidence: 0.9,
            run_id: "run-old",
            direction: "mixed",
            value: null,
            unit: null,
            compared_with: null,
            metric_id: null,
          },
        },
        {
          id: "sample-001|run:run-old|evidence:sample-001:1",
          label: "EvidenceSpan",
          properties: {
            paper_id: "sample-001",
            run_id: "run-old",
            sentence_text: "Evidence from the historical run.",
            sentence_index: 1,
            start_char: 30,
            end_char: 63,
          },
        },
      ],
      edges: [
        ...graph.edges,
        {
          source: "sample-001|run:run-1",
          relation: "EXTRACTED",
          target: "paper:sample-001",
          properties: {},
        },
        {
          source: "sample-001|run:run-old",
          relation: "EXTRACTED",
          target: "paper:sample-001",
          properties: {},
        },
        {
          source: "sample-001|run:run-old",
          relation: "ACCEPTED",
          target: "sample-001|run:run-old|finding:finding-1",
          properties: {},
        },
        {
          source: "paper:sample-001",
          relation: "REPORTS",
          target: "sample-001|run:run-old|finding:finding-1",
          properties: {},
        },
        {
          source: "sample-001|run:run-old|finding:finding-1",
          relation: "SUPPORTED_BY",
          target: "sample-001|run:run-old|evidence:sample-001:1",
          properties: {},
        },
      ],
    };
    apiMocks.getGraph.mockResolvedValue(historicalGraph);
    apiMocks.getExtractionRun.mockImplementation((runId: string) => {
      if (runId === "run-old") {
        return Promise.resolve([
          {
            ...extractionRun,
            findings: [
              {
                ...findings[0],
                claim_text: "Old run claim.",
                evidence: [
                  {
                    sentence_text: "Evidence from the historical run.",
                    sentence_index: 1,
                    start_char: 30,
                    end_char: 63,
                  },
                ],
              },
            ],
            run: {
              ...extractionRun.run,
              run_id: "run-old",
              mode: "rule",
              model: "historical-rule-engine",
              prompt_version: "rules-v2",
              started_at: "2026-07-29T00:00:00Z",
              completed_at: "2026-07-29T00:00:01Z",
            },
          },
        ]);
      }
      return Promise.resolve([extractionRun]);
    });
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /run extraction/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /Finding: Old run claim/i }),
    );

    expect(
      await screen.findByText("Evidence from the historical run."),
    ).toBeVisible();
    expect(apiMocks.getExtractionRun).toHaveBeenCalledWith("run-old");
    const details = screen.getByRole("complementary", {
      name: /node details/i,
    });
    expect(within(details).getByText("rule")).toBeVisible();
    expect(within(details).getByText("historical-rule-engine")).toBeVisible();
    expect(within(details).getByText("rules-v2")).toBeVisible();
    expect(within(details).getByText("academic-kg-v1")).toBeVisible();
    expect(within(details).getByText("research-extraction-v1")).toBeVisible();
    expect(within(details).getByText("2026-07-29T00:00:00Z")).toBeVisible();
    expect(within(details).getByText("2026-07-29T00:00:01Z")).toBeVisible();
    expect(within(details).getByText("Accepted").nextElementSibling).toHaveTextContent(
      "1",
    );
    expect(within(details).getByText("Rejected").nextElementSibling).toHaveTextContent(
      "0",
    );
    expect(screen.queryByText(/raw-secret/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/provider-secret/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("checkbox", { name: /^mock$/i }));

    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: /Finding: Old run claim/i }),
      ).not.toBeInTheDocument(),
    );
    expect(screen.queryByText("Old run claim.")).not.toBeInTheDocument();
    expect(screen.queryByText("historical-rule-engine")).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", {
        name: /Finding: It improves F1 by 4.2 points/i,
      }),
    ).toBeVisible();
  });

  it("ignores a retried evidence response after another finding is selected", async () => {
    const user = userEvent.setup();
    let resolveRetry:
      | ((value: Array<typeof extractionRun>) => void)
      | undefined;
    const historicalGraph: GraphSlice = {
      nodes: [
        ...graph.nodes,
        {
          id: "sample-001|run:run-old|finding:finding-1",
          label: "Finding",
          properties: {
            paper_id: "sample-001",
            finding_id: "finding-1",
            claim_text: "Old run claim.",
            confidence: 0.9,
            run_id: "run-old",
            direction: "mixed",
            value: null,
            unit: null,
            compared_with: null,
            metric_id: null,
          },
        },
        {
          id: "sample-001|run:run-old|evidence:sample-001:1",
          label: "EvidenceSpan",
          properties: {
            paper_id: "sample-001",
            run_id: "run-old",
            sentence_text: "Evidence from the historical run.",
            sentence_index: 1,
            start_char: 30,
            end_char: 63,
          },
        },
      ],
      edges: [
        ...graph.edges,
        {
          source: "paper:sample-001",
          relation: "REPORTS",
          target: "sample-001|run:run-old|finding:finding-1",
          properties: {},
        },
        {
          source: "sample-001|run:run-old|finding:finding-1",
          relation: "SUPPORTED_BY",
          target: "sample-001|run:run-old|evidence:sample-001:1",
          properties: {},
        },
      ],
    };
    const historicalExtraction = {
      ...extractionRun,
      findings: [
        {
          ...findings[0],
          claim_text: "Old run claim.",
          evidence: [
            {
              sentence_text: "Evidence from the historical run.",
              sentence_index: 1,
              start_char: 30,
              end_char: 63,
            },
          ],
        },
      ],
      run: { ...extractionRun.run, run_id: "run-old" },
    };
    apiMocks.getGraph.mockResolvedValue(historicalGraph);
    apiMocks.getExtractionRun.mockImplementation((runId: string) => {
      if (runId === "run-old") {
        return Promise.resolve([historicalExtraction]);
      }
      if (apiMocks.getExtractionRun.mock.calls.length === 1) {
        return Promise.reject(new Error("temporary detail failure"));
      }
      return new Promise((resolve) => {
        resolveRetry = resolve;
      });
    });
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /run extraction/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /retry evidence/i }),
    );
    await user.click(
      screen.getByRole("button", { name: /Finding: Old run claim/i }),
    );
    expect(
      await screen.findByText("Evidence from the historical run."),
    ).toBeVisible();

    resolveRetry?.([extractionRun]);

    await waitFor(() =>
      expect(
        screen.queryByText("We introduce a method."),
      ).not.toBeInTheDocument(),
    );
    expect(screen.getByText("Evidence from the historical run.")).toBeVisible();
  });

  it("clears stale graph data when a new extraction graph refresh fails", async () => {
    const user = userEvent.setup();
    apiMocks.runExtraction
      .mockResolvedValueOnce(runSummary)
      .mockResolvedValueOnce({ ...runSummary, run_id: "run-2" });
    apiMocks.getGraph
      .mockResolvedValueOnce(graph)
      .mockRejectedValueOnce(new Error("refresh failed"));
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /run extraction/i }),
    );
    await screen.findByText("5 nodes · 4 relationships");
    await user.click(
      screen.getByRole("button", { name: /run extraction/i }),
    );

    await screen.findByRole("alert");
    expect(
      screen.queryByText("5 nodes · 4 relationships"),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("run-2")).not.toBeInTheDocument();
  });

  it("applies paper text and year controls to the visible graph", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /load sample data/i }),
    );
    await user.click(
      await screen.findByRole("button", { name: /run extraction/i }),
    );
    await screen.findByText("5 nodes · 4 relationships");

    await user.type(
      screen.getByRole("searchbox", { name: /find a paper/i }),
      "unrelated",
    );
    expect(await screen.findByText("0 nodes · 0 relationships")).toBeVisible();

    await user.clear(
      screen.getByRole("searchbox", { name: /find a paper/i }),
    );
    await user.selectOptions(
      screen.getByRole("combobox", { name: /publication year/i }),
      "2023",
    );
    expect(await screen.findByText("0 nodes · 0 relationships")).toBeVisible();
    await user.selectOptions(
      screen.getByRole("combobox", { name: /publication year/i }),
      "2024",
    );
    expect(await screen.findByText("5 nodes · 4 relationships")).toBeVisible();
  });
});
