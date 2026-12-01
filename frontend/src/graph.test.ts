import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  getExtractionRun,
  getGraph,
  getPaperFindings,
  listPapers,
  runExtraction,
} from "./api";
import { buildComparisonRows } from "./components/ComparisonTable";
import { filterGraph, toCytoscapeElements } from "./graph";
import type { GraphSlice } from "./types";

const sampleGraph = {
  nodes: [
    {
      id: "paper-1",
      label: "Paper",
      properties: {
        paper_id: "paper-1",
        title: "Evidence-linked extraction",
        abstract: "A compact abstract.",
        source: "sample",
        doi: null,
        year: 2024,
        source_url: null,
      },
    },
    {
      id: "finding-high",
      label: "Finding",
      properties: {
        paper_id: "paper-1",
        finding_id: "finding-high",
        claim_text: "The method improves F1.",
        confidence: 0.92,
        run_id: "run-1",
        direction: "increase",
        value: "4.2",
        unit: "points",
        compared_with: null,
        metric_id: null,
      },
    },
    {
      id: "finding-low",
      label: "Finding",
      properties: {
        paper_id: "paper-1",
        finding_id: "finding-low",
        claim_text: "A weakly supported claim.",
        confidence: 0.51,
        run_id: "run-1",
        direction: null,
        value: null,
        unit: null,
        compared_with: null,
        metric_id: null,
      },
    },
    {
      id: "evidence-high",
      label: "EvidenceSpan",
      properties: {
        paper_id: "paper-1",
        run_id: "run-1",
        sentence_text: "The method improves F1.",
        sentence_index: 1,
        start_char: 20,
        end_char: 43,
      },
    },
    {
      id: "evidence-low",
      label: "EvidenceSpan",
      properties: {
        paper_id: "paper-1",
        run_id: "run-1",
        sentence_text: "A weakly supported claim.",
        sentence_index: 2,
        start_char: 44,
        end_char: 69,
      },
    },
    {
      id: "method-1",
      label: "Method",
      properties: {
        entity_type: "Method",
        canonical_name: "ontology guided extraction",
      },
    },
    {
      id: "dataset-1",
      label: "Dataset",
      properties: {
        entity_type: "Dataset",
        canonical_name: "samplebench",
      },
    },
  ],
  edges: [
    {
      id: "edge-1",
      source: "finding-high",
      relation: "SUPPORTED_BY",
      target: "evidence-high",
      properties: {},
    },
    {
      source: "finding-low",
      relation: "SUPPORTED_BY",
      target: "evidence-low",
      properties: {},
    },
    {
      source: "paper-1",
      relation: "USES_METHOD",
      target: "method-1",
      properties: {},
    },
    {
      source: "paper-1",
      relation: "EVALUATED_ON",
      target: "dataset-1",
      properties: {},
    },
  ],
} satisfies GraphSlice;

describe("toCytoscapeElements", () => {
  it("preserves provenance on Cytoscape edges", () => {
    const elements = toCytoscapeElements(sampleGraph);
    const edge = elements.find((item) => item.data.id === "edge-1");

    expect(edge?.data.relation).toBe("SUPPORTED_BY");
    expect(edge?.data.runId).toBe("run-1");
  });

  it("generates a deterministic ID when the API edge has no ID", () => {
    const first = toCytoscapeElements(sampleGraph);
    const second = toCytoscapeElements(structuredClone(sampleGraph));
    const firstEdge = first.find(
      (item) =>
        item.data.source === "finding-low" &&
        item.data.target === "evidence-low",
    );
    const secondEdge = second.find(
      (item) =>
        item.data.source === "finding-low" &&
        item.data.target === "evidence-low",
    );

    expect(firstEdge?.data.id).toBe(
      "edge:finding-low:SUPPORTED_BY:evidence-low",
    );
    expect(secondEdge?.data.id).toBe(firstEdge?.data.id);
  });
});

describe("filterGraph", () => {
  it("filters low-confidence findings and their orphan evidence", () => {
    const result = filterGraph(sampleGraph, {
      paperIds: [],
      entityTypes: [],
      extractionModes: [],
      minConfidence: 0.8,
      paperSearch: "",
      year: null,
    });

    expect(result.nodes.map((node) => node.id)).not.toContain("finding-low");
    expect(result.nodes.map((node) => node.id)).not.toContain("evidence-low");
    expect(result.edges).not.toContainEqual(
      expect.objectContaining({ source: "finding-low" }),
    );
  });

  it("composes paper, entity-type, and confidence filters without mutation", () => {
    const original = structuredClone(sampleGraph);
    const result = filterGraph(sampleGraph, {
      paperIds: ["paper-1"],
      entityTypes: ["Method"],
      extractionModes: [],
      minConfidence: 0.8,
      paperSearch: "",
      year: null,
    });

    expect(result.nodes.map((node) => node.id)).toEqual([
      "paper-1",
      "finding-high",
      "evidence-high",
      "method-1",
    ]);
    expect(result.edges.map((edge) => edge.relation)).toEqual([
      "SUPPORTED_BY",
      "USES_METHOD",
    ]);
    expect(sampleGraph).toEqual(original);
  });

  it("applies paper text and year filters to the graph itself", () => {
    const textMiss = filterGraph(sampleGraph, {
      paperIds: [],
      entityTypes: [],
      extractionModes: [],
      minConfidence: 0,
      paperSearch: "unrelated title",
      year: null,
    });
    const yearMiss = filterGraph(sampleGraph, {
      paperIds: [],
      entityTypes: [],
      extractionModes: [],
      minConfidence: 0,
      paperSearch: "",
      year: 2023,
    });

    expect(textMiss).toEqual({ nodes: [], edges: [] });
    expect(yearMiss).toEqual({ nodes: [], edges: [] });
  });

  it("keeps one shared entity through paper and run provenance filters", () => {
    const sharedGraph: GraphSlice = {
      nodes: [
        {
          id: "paper-a",
          label: "Paper",
          properties: {
            paper_id: "paper-a",
            title: "Paper A",
            abstract: "A.",
            source: "test",
            doi: null,
            year: 2024,
            source_url: null,
          },
        },
        {
          id: "paper-b",
          label: "Paper",
          properties: {
            paper_id: "paper-b",
            title: "Paper B",
            abstract: "B.",
            source: "test",
            doi: null,
            year: 2025,
            source_url: null,
          },
        },
        {
          id: "run-a",
          label: "ExtractionRun",
          properties: {
            paper_id: "paper-a",
            run_id: "run-a",
            mode: "mock",
            model: "mock",
            prompt_version: "mock-v1",
            ontology_version: "v1",
            schema_version: "v1",
            started_at: "2026-07-30T00:00:00Z",
            completed_at: "2026-07-30T00:00:01Z",
            accepted_count: 1,
            rejected_count: 0,
          },
        },
        {
          id: "run-b",
          label: "ExtractionRun",
          properties: {
            paper_id: "paper-b",
            run_id: "run-b",
            mode: "rule",
            model: "rules",
            prompt_version: "rules-v1",
            ontology_version: "v1",
            schema_version: "v1",
            started_at: "2026-07-30T00:00:00Z",
            completed_at: "2026-07-30T00:00:01Z",
            accepted_count: 1,
            rejected_count: 0,
          },
        },
        {
          id: "entity:method:shared",
          label: "Method",
          properties: {
            entity_type: "Method",
            canonical_name: "shared method",
          },
        },
      ],
      edges: [
        {
          source: "paper-a",
          relation: "USES_METHOD",
          target: "entity:method:shared",
          properties: {},
        },
        {
          source: "paper-b",
          relation: "USES_METHOD",
          target: "entity:method:shared",
          properties: {},
        },
        {
          source: "run-a",
          relation: "ACCEPTED",
          target: "entity:method:shared",
          properties: {},
        },
        {
          source: "run-b",
          relation: "ACCEPTED",
          target: "entity:method:shared",
          properties: {},
        },
      ],
    };

    const paperFiltered = filterGraph(sharedGraph, {
      paperIds: ["paper-a"],
      entityTypes: [],
      extractionModes: [],
      minConfidence: 0,
      paperSearch: "",
      year: null,
    });
    const modeFiltered = filterGraph(sharedGraph, {
      paperIds: [],
      entityTypes: [],
      extractionModes: ["mock"],
      minConfidence: 0,
      paperSearch: "",
      year: null,
    });

    expect(paperFiltered.nodes.map((node) => node.id)).toContain(
      "entity:method:shared",
    );
    expect(paperFiltered.edges).toContainEqual(
      expect.objectContaining({ source: "paper-a" }),
    );
    expect(paperFiltered.edges).not.toContainEqual(
      expect.objectContaining({ source: "paper-b" }),
    );
    expect(modeFiltered.nodes.map((node) => node.id)).toContain(
      "entity:method:shared",
    );
    expect(modeFiltered.edges).toContainEqual(
      expect.objectContaining({ source: "run-a" }),
    );
    expect(modeFiltered.edges).not.toContainEqual(
      expect.objectContaining({ source: "run-b" }),
    );
  });

  it("filters every run-associated node and edge by extraction mode", () => {
    const multiRunGraph: GraphSlice = {
      nodes: [
        ...sampleGraph.nodes,
        {
          id: "run-1",
          label: "ExtractionRun",
          properties: {
            paper_id: "paper-1",
            run_id: "run-1",
            mode: "mock",
            model: "deterministic-mock",
            prompt_version: "mock-v1",
            ontology_version: "academic-kg-v1",
            schema_version: "research-extraction-v1",
            started_at: "2026-07-30T00:00:00Z",
            completed_at: "2026-07-30T00:00:01Z",
            accepted_count: 2,
            rejected_count: 0,
          },
        },
        {
          id: "run-old",
          label: "ExtractionRun",
          properties: {
            paper_id: "paper-1",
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
          id: "finding-old",
          label: "Finding",
          properties: {
            paper_id: "paper-1",
            finding_id: "finding-old",
            claim_text: "Historical rule claim.",
            confidence: 0.95,
            run_id: "run-old",
            direction: "mixed",
            value: null,
            unit: null,
            compared_with: null,
            metric_id: null,
          },
        },
        {
          id: "evidence-old",
          label: "EvidenceSpan",
          properties: {
            paper_id: "paper-1",
            run_id: "run-old",
            sentence_text: "Historical rule evidence.",
            sentence_index: 0,
            start_char: 0,
            end_char: 25,
          },
        },
        {
          id: "method-old",
          label: "Method",
          properties: {
            entity_type: "Method",
            canonical_name: "historical rule method",
          },
        },
      ],
      edges: [
        ...sampleGraph.edges,
        {
          source: "run-1",
          relation: "EXTRACTED",
          target: "paper-1",
          properties: {},
        },
        {
          source: "run-old",
          relation: "EXTRACTED",
          target: "paper-1",
          properties: {},
        },
        {
          source: "run-1",
          relation: "ACCEPTED",
          target: "method-1",
          properties: {},
        },
        {
          source: "run-1",
          relation: "ACCEPTED",
          target: "dataset-1",
          properties: {},
        },
        {
          source: "run-old",
          relation: "ACCEPTED",
          target: "finding-old",
          properties: {},
        },
        {
          source: "run-old",
          relation: "ACCEPTED",
          target: "method-old",
          properties: {},
        },
        {
          source: "paper-1",
          relation: "REPORTS",
          target: "finding-old",
          properties: {},
        },
        {
          source: "finding-old",
          relation: "SUPPORTED_BY",
          target: "evidence-old",
          properties: {},
        },
        {
          source: "paper-1",
          relation: "USES_METHOD",
          target: "method-old",
          properties: {},
        },
        {
          id: "cross-run-leak",
          source: "finding-high",
          relation: "SUPPORTED_BY",
          target: "evidence-old",
          properties: {},
        },
      ],
    };

    const result = filterGraph(multiRunGraph, {
      paperIds: [],
      entityTypes: [],
      extractionModes: ["mock"],
      minConfidence: 0,
      paperSearch: "",
      year: null,
    });

    expect(result.nodes.map((node) => node.id)).toEqual(
      expect.arrayContaining([
        "paper-1",
        "run-1",
        "finding-high",
        "finding-low",
        "evidence-high",
        "evidence-low",
        "method-1",
        "dataset-1",
      ]),
    );
    const removedNodeIds = new Set([
      "run-old",
      "finding-old",
      "evidence-old",
      "method-old",
    ]);
    expect(
      result.nodes
        .map((node) => node.id)
        .filter((nodeId) => removedNodeIds.has(nodeId)),
    ).toEqual([]);
    expect(
      result.edges.filter(
        (edge) =>
          removedNodeIds.has(edge.source) || removedNodeIds.has(edge.target),
      ),
    ).toEqual([]);

    const allModes = filterGraph(multiRunGraph, {
      paperIds: [],
      entityTypes: [],
      extractionModes: ["mock", "rule"],
      minConfidence: 0,
      paperSearch: "",
      year: null,
    });
    expect(allModes.edges).not.toEqual(
      expect.arrayContaining([
        expect.objectContaining({ id: "cross-run-leak" }),
      ]),
    );
  });
});

describe("buildComparisonRows", () => {
  it("uses only related entities from the finding extraction run", () => {
    const mixedRunGraph: GraphSlice = {
      nodes: [
        ...sampleGraph.nodes,
        {
          id: "run-1",
          label: "ExtractionRun",
          properties: {
            paper_id: "paper-1",
            run_id: "run-1",
            mode: "mock",
            model: "deterministic-mock",
            prompt_version: "mock-v1",
            ontology_version: "academic-kg-v1",
            schema_version: "research-extraction-v1",
            started_at: "2026-07-30T00:00:00Z",
            completed_at: "2026-07-30T00:00:01Z",
            accepted_count: 2,
            rejected_count: 0,
          },
        },
        {
          id: "method-old",
          label: "Method",
          properties: {
            entity_type: "Method",
            canonical_name: "historical method",
          },
        },
      ],
      edges: [
        ...sampleGraph.edges,
        {
          source: "run-1",
          relation: "ACCEPTED",
          target: "method-1",
          properties: {},
        },
        {
          source: "run-1",
          relation: "ACCEPTED",
          target: "dataset-1",
          properties: {},
        },
        {
          source: "paper-1",
          relation: "USES_METHOD",
          target: "method-old",
          properties: {},
        },
      ],
    };

    const rows = buildComparisonRows(mixedRunGraph);
    const currentRow = rows.find((row) => row.id === "finding-high");

    expect(currentRow?.methods).toBe("ontology guided extraction");
    expect(currentRow?.methods).not.toContain("historical method");
  });
});

describe("API response safety", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("rejects successful non-JSON and no-content graph responses safely", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response("<html>proxy page</html>", {
          status: 200,
          headers: { "Content-Type": "text/html" },
        }),
      )
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(getGraph()).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(getGraph()).rejects.toMatchObject({
      status: 204,
      detail: "The server returned an invalid response.",
    });
  });

  it("rejects malformed top-level JSON and ignores raw non-JSON errors", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ nodes: "wrong", edges: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response("neo4j://user:secret@internal", {
          status: 502,
          headers: { "Content-Type": "text/plain" },
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    await expect(getGraph()).rejects.toBeInstanceOf(ApiError);
    await expect(getGraph()).rejects.toMatchObject({
      status: 502,
      detail: "Unable to load graph data. Please try again.",
    });
  });

  it("never exposes a JSON server detail containing credentials", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail:
              "postgres://researcher:secret@internal token=provider-secret",
          }),
          {
            status: 503,
            headers: { "Content-Type": "application/json" },
          },
        ),
      ),
    );

    await expect(getGraph()).rejects.toMatchObject({
      status: 503,
      detail: "Unable to load graph data. Please try again.",
    });
    await expect(getGraph()).rejects.not.toMatchObject({
      detail: expect.stringContaining("secret"),
    });
  });

  it("rejects graph nodes that do not match their discriminated label", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            nodes: [{ id: "paper-1", label: "Paper", properties: {} }],
            edges: [],
          }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        ),
      ),
    );

    await expect(getGraph()).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
  });

  it("rejects duplicate graph node IDs and dangling edge endpoints", async () => {
    const duplicateGraph = {
      nodes: [...sampleGraph.nodes, sampleGraph.nodes[0]],
      edges: sampleGraph.edges,
    };
    const danglingGraph = {
      nodes: sampleGraph.nodes,
      edges: [
        ...sampleGraph.edges,
        {
          source: "finding-high",
          relation: "SUPPORTED_BY",
          target: "missing-evidence",
          properties: {},
        },
      ],
    };
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify(duplicateGraph), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify(danglingGraph), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        ),
    );

    await expect(getGraph()).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(getGraph()).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
  });

  it.each([
    {
      name: "duplicate explicit edge IDs",
      graph: {
        nodes: sampleGraph.nodes,
        edges: [
          { ...sampleGraph.edges[0], id: "shared-edge-id" },
          { ...sampleGraph.edges[2], id: "shared-edge-id" },
        ],
      },
    },
    {
      name: "duplicate derived edge IDs",
      graph: {
        nodes: sampleGraph.nodes,
        edges: [
          sampleGraph.edges[1],
          structuredClone(sampleGraph.edges[1]),
        ],
      },
    },
    {
      name: "an effective edge ID colliding with a node ID",
      graph: {
        nodes: [
          ...sampleGraph.nodes,
          {
            id: "edge:finding-low:SUPPORTED_BY:evidence-low",
            label: "Paper",
            properties: {
              paper_id: "paper-collision",
              title: "ID collision fixture",
              abstract: "A valid paper node with a colliding element ID.",
              source: "sample",
              doi: null,
              year: 2024,
              source_url: null,
            },
          },
        ],
        edges: sampleGraph.edges,
      },
    },
  ])("rejects $name", async ({ graph }) => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(graph), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    await expect(getGraph()).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
  });

  it("accepts a valid Task 7 graph whose edge IDs are derived", async () => {
    const graphWithoutExplicitIds = {
      nodes: sampleGraph.nodes,
      edges: sampleGraph.edges.map(({ id: _id, ...edge }) => edge),
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(graphWithoutExplicitIds), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    await expect(getGraph()).resolves.toEqual(graphWithoutExplicitIds);
  });

  it("rejects negative and inverted extraction evidence coordinates", async () => {
    const validNegativeCoordinates = {
      paper_id: "paper-1",
      research_problems: [],
      methods: [],
      datasets: [],
      metrics: [],
      findings: [
        {
          finding_id: "finding-negative-offset",
          claim_text: "Offsets follow the stable Task 7 schema.",
          direction: null,
          value: null,
          unit: null,
          compared_with: null,
          metric_id: null,
          evidence: [
            {
              sentence_text: "Stable coordinates.",
              sentence_index: -1,
              start_char: -5,
              end_char: -1,
            },
          ],
          confidence: 1,
        },
      ],
      run: {
        run_id: "run-negative-offset",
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
    const invertedCoordinates = {
      ...validNegativeCoordinates,
      findings: [
        {
          ...validNegativeCoordinates.findings[0],
          evidence: [
            {
              ...validNegativeCoordinates.findings[0].evidence[0],
              start_char: -1,
              end_char: -5,
            },
          ],
        },
      ],
    };
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify([validNegativeCoordinates]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify([invertedCoordinates]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        ),
    );

    await expect(
      getExtractionRun("run-negative-offset"),
    ).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(
      getExtractionRun("run-negative-offset"),
    ).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
  });

  it("validates every extraction structure consumed by the UI", async () => {
    const validExtraction = {
      paper_id: "paper-1",
      research_problems: [],
      methods: [],
      datasets: [],
      metrics: [],
      findings: [
        {
          finding_id: "finding-1",
          claim_text: "The method improves F1.",
          direction: "increase",
          value: "4.2",
          unit: "points",
          compared_with: null,
          metric_id: null,
          evidence: [
            {
              sentence_text: "The method improves F1.",
              sentence_index: 1,
              start_char: 20,
              end_char: 43,
            },
          ],
          confidence: 0.92,
        },
      ],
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
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify([validExtraction]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify([
              {
                ...validExtraction,
                findings: [
                  {
                    ...validExtraction.findings[0],
                    evidence: [
                      {
                        ...validExtraction.findings[0].evidence[0],
                        start_char: "credential=wrong-type",
                      },
                    ],
                  },
                ],
              },
            ]),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify([
              {
                ...validExtraction,
                run: {
                  ...validExtraction.run,
                  model: null,
                },
              },
            ]),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify([
              {
                ...validExtraction,
                methods: [{}],
              },
            ]),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify([
              {
                ...validExtraction,
                findings: [
                  {
                    ...validExtraction.findings[0],
                    direction: "credential=not-a-direction",
                  },
                ],
              },
            ]),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify([
              {
                ...validExtraction,
                raw_response: "protected-trace-must-not-be-public",
                provider_metadata: {
                  attempts: ["protected-trace-must-not-be-public"],
                },
              },
            ]),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        ),
    );

    await expect(getExtractionRun("run-1")).resolves.toEqual([
      validExtraction,
    ]);
    await expect(getExtractionRun("run-1")).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(getExtractionRun("run-1")).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(getExtractionRun("run-1")).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(getExtractionRun("run-1")).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(getExtractionRun("run-1")).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
  });

  it("rejects malformed paper and extraction-summary primitives", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify([
              {
                paper_id: "paper-1",
                title: "Invalid year",
                abstract: "Abstract",
                source: "sample",
                doi: null,
                year: 2024.5,
                source_url: null,
              },
            ]),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({
              run_id: "run-1",
              status: "completed",
              accepted_count: 1.5,
              rejected_count: 0,
            }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          ),
        ),
    );

    await expect(listPapers()).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
    await expect(runExtraction("mock")).rejects.toMatchObject({
      status: 200,
      detail: "The server returned an invalid response.",
    });
  });

  it("URL-encodes finding paths and repeated graph query values", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response("[]", {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ nodes: [], edges: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    await getPaperFindings("paper /?#");
    await getGraph({
      paperIds: ["paper /?#", "paper-2"],
      entityTypes: ["Method"],
      limit: 25,
    });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "http://localhost:8000/papers/paper%20%2F%3F%23/findings",
    );
    const graphUrl = new URL(fetchMock.mock.calls[1][0]);
    expect(graphUrl.searchParams.getAll("paper_ids")).toEqual([
      "paper /?#",
      "paper-2",
    ]);
    expect(graphUrl.searchParams.getAll("entity_types")).toEqual(["Method"]);
    expect(graphUrl.searchParams.get("limit")).toBe("25");
  });
});
