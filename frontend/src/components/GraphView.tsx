import cytoscape, {
  type Core,
  type EventObjectNode,
  type StylesheetStyle,
} from "cytoscape";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  graphNodeDisplayName,
  toCytoscapeElements,
} from "../graph";
import type { GraphSlice, NodeLabel } from "../types";

const LEGEND: Array<{ label: NodeLabel; color: string }> = [
  { label: "Paper", color: "#234b5d" },
  { label: "ResearchProblem", color: "#8a5a44" },
  { label: "Method", color: "#47796f" },
  { label: "Dataset", color: "#536f96" },
  { label: "Metric", color: "#756887" },
  { label: "Finding", color: "#b76755" },
  { label: "EvidenceSpan", color: "#c6923e" },
  { label: "ExtractionRun", color: "#66715d" },
];

const STYLES: StylesheetStyle[] = [
  {
    selector: "node",
    style: {
      label: "data(displayName)",
      color: "#1f2d30",
      "font-family": "Inter, ui-sans-serif, system-ui",
      "font-size": 10,
      "text-wrap": "ellipsis",
      "text-max-width": "105px",
      "text-valign": "bottom",
      "text-margin-y": 7,
      "background-color": "#8b9995",
      "border-width": 2,
      "border-color": "#ffffff",
      width: 34,
      height: 34,
    },
  },
  {
    selector: 'node[label = "Paper"]',
    style: {
      "background-color": "#234b5d",
      shape: "round-rectangle",
      width: 46,
      height: 40,
    },
  },
  {
    selector: 'node[label = "ResearchProblem"]',
    style: { "background-color": "#8a5a44", shape: "diamond" },
  },
  {
    selector: 'node[label = "Method"]',
    style: { "background-color": "#47796f", shape: "round-rectangle" },
  },
  {
    selector: 'node[label = "Dataset"]',
    style: { "background-color": "#536f96", shape: "hexagon" },
  },
  {
    selector: 'node[label = "Metric"]',
    style: { "background-color": "#756887", shape: "ellipse" },
  },
  {
    selector: 'node[label = "Finding"]',
    style: {
      "background-color": "#b76755",
      shape: "round-rectangle",
      width: 42,
      height: 36,
    },
  },
  {
    selector: 'node[label = "EvidenceSpan"]',
    style: { "background-color": "#c6923e", shape: "tag" },
  },
  {
    selector: 'node[label = "ExtractionRun"]',
    style: { "background-color": "#66715d", shape: "barrel" },
  },
  {
    selector: "edge",
    style: {
      width: 1.4,
      "line-color": "#aeb8b4",
      "target-arrow-color": "#aeb8b4",
      "target-arrow-shape": "triangle",
      "curve-style": "bezier",
      label: "data(relation)",
      "font-size": 7,
      color: "#65736f",
      "text-background-color": "#f7f8f5",
      "text-background-opacity": 0.8,
      "text-background-padding": "2px",
    },
  },
  {
    selector: ".keyboard-selected",
    style: {
      "border-width": 5,
      "border-color": "#143742",
      "overlay-color": "#143742",
      "overlay-opacity": 0.08,
    },
  },
  {
    selector: ".evidence-highlight",
    style: {
      "border-width": 6,
      "border-color": "#f4c96b",
      "overlay-color": "#f4c96b",
      "overlay-opacity": 0.16,
    },
  },
];

interface GraphViewProps {
  graph: GraphSlice;
  selectedNodeId: string | null;
  highlightedEvidenceNodeIds: string[];
  onSelect: (nodeId: string) => void;
}

export default function GraphView({
  graph,
  selectedNodeId,
  highlightedEvidenceNodeIds,
  onSelect,
}: GraphViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);
  const [neighborhoodOnly, setNeighborhoodOnly] = useState(false);
  const visibleGraph = useMemo(() => {
    if (!neighborhoodOnly || !selectedNodeId) {
      return graph;
    }
    const nodeIds = new Set([selectedNodeId]);
    graph.edges.forEach((edge) => {
      if (edge.source === selectedNodeId || edge.target === selectedNodeId) {
        nodeIds.add(edge.source);
        nodeIds.add(edge.target);
      }
    });
    return {
      nodes: graph.nodes.filter((node) => nodeIds.has(node.id)),
      edges: graph.edges.filter(
        (edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target),
      ),
    };
  }, [graph, neighborhoodOnly, selectedNodeId]);
  const elements = useMemo(
    () => toCytoscapeElements(visibleGraph),
    [visibleGraph],
  );

  useEffect(() => {
    setNeighborhoodOnly(false);
  }, [graph]);

  useEffect(() => {
    if (!containerRef.current || visibleGraph.nodes.length === 0) {
      return;
    }
    cyRef.current?.destroy();
    const instance = cytoscape({
      container: containerRef.current,
      elements,
      style: STYLES,
      layout: {
        name: "cose",
        animate: false,
        fit: true,
        padding: 28,
      },
      minZoom: 0.25,
      maxZoom: 2.5,
    });
    const handleNodeTap = (event: EventObjectNode) => {
      onSelect(event.target.id());
    };
    instance.on("tap", "node", handleNodeTap);
    cyRef.current = instance;

    return () => {
      instance.off("tap", "node", handleNodeTap);
      instance.destroy();
      if (cyRef.current === instance) {
        cyRef.current = null;
      }
    };
  }, [elements, onSelect, visibleGraph.nodes.length]);

  useEffect(() => {
    const instance = cyRef.current;
    if (!instance) {
      return;
    }
    instance.elements().unselect();
    instance.elements().removeClass("keyboard-selected evidence-highlight");
    if (selectedNodeId) {
      const selected = instance.getElementById(selectedNodeId);
      selected.select();
      selected.addClass("keyboard-selected");
    }
    highlightedEvidenceNodeIds.forEach((evidenceNodeId) => {
      const evidence = instance.getElementById(evidenceNodeId);
      evidence.select();
      evidence.addClass("evidence-highlight");
    });
  }, [highlightedEvidenceNodeIds, selectedNodeId]);

  return (
    <section className="panel graph-panel" aria-labelledby="graph-heading">
      <div className="panel-heading graph-heading-row">
        <div>
          <p className="eyebrow">Bounded graph slice</p>
          <h2 id="graph-heading">Research graph</h2>
        </div>
        <div className="graph-heading-actions">
          <p className="graph-summary" aria-live="polite">
            {visibleGraph.nodes.length} nodes · {visibleGraph.edges.length}{" "}
            relationships
          </p>
          {graph.nodes.length > 0 && (
            <button
              type="button"
              className="text-button"
              disabled={!selectedNodeId}
              onClick={() => setNeighborhoodOnly((current) => !current)}
            >
              {neighborhoodOnly
                ? "Show full graph"
                : "Focus on selected neighborhood"}
            </button>
          )}
        </div>
      </div>

      <ul className="node-legend" aria-label="Graph node types">
        {LEGEND.map((entry) => (
          <li key={entry.label}>
            <span
              className="legend-swatch"
              style={{ backgroundColor: entry.color }}
            />
            {entry.label}
          </li>
        ))}
      </ul>

      {visibleGraph.nodes.length === 0 ? (
        <div className="empty-state graph-empty">
          <span className="empty-glyph" aria-hidden="true">
            ◌
          </span>
          <h3>No graph data to display</h3>
          <p>
            Load sample papers, choose mock extraction, and run the pipeline.
          </p>
        </div>
      ) : (
        <>
          <div
            ref={containerRef}
            className="graph-canvas"
            role="img"
            aria-label="Interactive academic knowledge graph"
            aria-describedby="graph-access-note"
          />
          <div className="accessible-node-browser">
            <p id="graph-access-note">
              Use these controls to select any graph node without the canvas.
            </p>
            <div className="node-button-list">
              {visibleGraph.nodes.map((node) => (
                <button
                  type="button"
                  key={node.id}
                  aria-pressed={selectedNodeId === node.id}
                  onClick={() => onSelect(node.id)}
                >
                  <span>{node.label}:</span>
                  {graphNodeDisplayName(node)}
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
