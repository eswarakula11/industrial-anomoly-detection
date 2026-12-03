/** Cytoscape.js graph component — Phase 8: full interactive knowledge graph. */

import { useEffect, useRef, useCallback } from "react";
import Cytoscape from "cytoscape";
// @ts-ignore
import coseBilkent from "cytoscape-cose-bilkent";
import type { GraphData } from "@/types";

Cytoscape.use(coseBilkent);

export type LayoutName = "cose-bilkent" | "breadthfirst" | "concentric" | "circle" | "grid" | "random";

const NODE_STYLES: Record<string, any> = {
  normal:               { "background-color": "#22c55e", shape: "ellipse",          width: 34, height: 34 },
  anomaly:              { "background-color": "#ef4444", shape: "ellipse",          width: 48, height: 48, "border-width": 4, "border-color": "#fecaca" },
  machine:              { "background-color": "#3b82f6", shape: "rectangle",        width: 65, height: 42 },
  component:            { "background-color": "#06b6d4", shape: "roundrectangle",   width: 55, height: 36 },
  sensor:               { "background-color": "#22c55e", shape: "ellipse",          width: 42, height: 42 },
  image_inspection:     { "background-color": "#f97316", shape: "diamond",          width: 48, height: 48 },
  image_anomaly:        { "background-color": "#ef4444", shape: "triangle",         width: 44, height: 44 },
  sensor_observation:   { "background-color": "#10b981", shape: "roundrectangle",   width: 48, height: 36 },
  sensor_anomaly:       { "background-color": "#ef4444", shape: "triangle",         width: 44, height: 44 },
  text_report:          { "background-color": "#a855f7", shape: "hexagon",          width: 52, height: 46 },
  symptom:              { "background-color": "#eab308", shape: "ellipse",          width: 38, height: 38 },
  defect:               { "background-color": "#f97316", shape: "diamond",          width: 42, height: 42 },
  failure_mode:         { "background-color": "#991b1b", shape: "triangle",         width: 42, height: 42 },
  fault_code:           { "background-color": "#b91c1c", shape: "roundrectangle",   width: 42, height: 32 },
  maintenance_action:   { "background-color": "#14b8a6", shape: "roundrectangle",   width: 48, height: 36 },
  root_cause_candidate: { "background-color": "#f59e0b", shape: "star",             width: 54, height: 54 },
  technical_document:   { "background-color": "#6b7280", shape: "hexagon",          width: 48, height: 42 },
  fusion_result:        { "background-color": "#8b5cf6", shape: "roundrectangle",   width: 52, height: 36 },
};

const EDGE_STYLES: Record<string, any> = {
  verified:    { "line-style": "solid",  "line-color": "#10b981", width: 2 },
  inferred:    { "line-style": "dashed", "line-color": "#f59e0b", width: 2 },
  hypothetical:{ "line-style": "dotted", "line-color": "#ef4444", width: 2 },
  confirmed:   { "line-style": "solid",  "line-color": "#22c55e", width: 3 },
  rejected:    { "line-style": "dashed", "line-color": "#475569", width: 1 },
};

interface Props {
  data: GraphData;
  layout?: LayoutName;
  onNodeSelect?: (node: any) => void;
  onEdgeSelect?: (edge: any) => void;
  highlightedNodeIds?: Set<string>;
}

export function CytoscapeGraph({ data, layout = "cose-bilkent", onNodeSelect, onEdgeSelect, highlightedNodeIds }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Cytoscape.Core | null>(null);

  const buildStyle = useCallback((): any[] => {
    const style: any[] = [
      {
        selector: "node",
        style: {
          label: "data(label)",
          "text-valign": "bottom",
          "text-wrap": "wrap",
          "font-size": "9px",
          color: "#e2e8f0",
          "text-max-width": "90px",
          "text-margin-y": 4,
        },
      },
      {
        selector: "edge",
        style: {
          label: "data(type)",
          "font-size": "7px",
          color: "#94a3b8",
          "text-rotation": "autorotate",
          "curve-style": "bezier",
          "target-arrow-shape": "triangle",
          "arrow-scale": 0.8,
        },
      },
    ];

    for (const [type, st] of Object.entries(NODE_STYLES)) {
      style.push({ selector: `node[type = "${type}"]`, style: st });
    }

    for (const [status, st] of Object.entries(EDGE_STYLES)) {
      style.push({ selector: `edge[verification_status = "${status}"]`, style: st });
    }

    // Confirmed root-cause candidate: bright green star
    style.push({
      selector: 'node[type = "root_cause_candidate"][verification_status = "confirmed"]',
      style: { "background-color": "#22c55e", "border-width": 4, "border-color": "#22c55e" },
    });

    // Highlighted nodes
    if (highlightedNodeIds && highlightedNodeIds.size > 0) {
      style.push({
        selector: "node",
        style: { opacity: 0.3 },
      });
      for (const nid of Array.from(highlightedNodeIds)) {
        style.push({
          selector: `node[id = "${nid}"]`,
          style: { opacity: 1, "border-width": 3, "border-color": "#f59e0b" },
        });
      }
    }

    return style;
  }, [highlightedNodeIds]);

  useEffect(() => {
    if (!containerRef.current || !data) return;

    const elements = [...(data.nodes || []), ...(data.edges || [])];
    if (elements.length === 0) {
      cyRef.current?.destroy();
      cyRef.current = null;
      return;
    }

    const layoutConfig: any = layout === "cose-bilkent"
      ? { name: "cose-bilkent", animate: true, animationDuration: 400, idealEdgeLength: 120, nodeRepulsion: 4500 }
      : { name: layout, animate: true };

    const cy = Cytoscape({
      container: containerRef.current,
      elements,
      style: buildStyle(),
      layout: layoutConfig,
      wheelSensitivity: 0.3,
      minZoom: 0.1,
      maxZoom: 5,
    });

    cyRef.current = cy;

    cy.on("tap", "node", (evt: any) => onNodeSelect?.(evt.target.data()));
    cy.on("tap", "edge", (evt: any) => onEdgeSelect?.(evt.target.data()));
    cy.on("tap", (evt: any) => {
      if (evt.target === cy) { onNodeSelect?.(null); onEdgeSelect?.(null); }
    });

    return () => { cy.destroy(); cyRef.current = null; };
  }, [data, layout]);

  // Update styles when highlights change without rebuilding
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.style(buildStyle() as any);
  }, [highlightedNodeIds, buildStyle]);

  const fitGraph = () => cyRef.current?.fit(undefined, 50);

  const relayout = (name: LayoutName) => {
    const cy = cyRef.current;
    if (!cy) return;
    const layoutConfig: any = name === "cose-bilkent"
      ? { name: "cose-bilkent", animate: true, animationDuration: 400, idealEdgeLength: 120 }
      : { name, animate: true };
    cy.layout(layoutConfig).run();
  };

  const exportPng = () => {
    const cy = cyRef.current;
    if (!cy) return;
    const png = cy.png({ output: "blob", bg: "#0f172a", scale: 2 });
    const url = URL.createObjectURL(png as Blob);
    const a = document.createElement("a");
    a.href = url; a.download = "knowledge_graph.png"; a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="relative w-full h-full">
      <div ref={containerRef} className="w-full h-full min-h-[500px] bg-slate-950 rounded-lg" />
      <div className="absolute top-2 right-2 flex gap-1 flex-wrap">
        <button onClick={fitGraph} className="px-2 py-1 text-xs bg-slate-800 text-slate-300 rounded hover:bg-slate-700">Fit</button>
        <button onClick={() => relayout("cose-bilkent")} className="px-2 py-1 text-xs bg-slate-800 text-slate-300 rounded hover:bg-slate-700">Force</button>
        <button onClick={() => relayout("breadthfirst")} className="px-2 py-1 text-xs bg-slate-800 text-slate-300 rounded hover:bg-slate-700">Tree</button>
        <button onClick={() => relayout("concentric")} className="px-2 py-1 text-xs bg-slate-800 text-slate-300 rounded hover:bg-slate-700">Concentric</button>
        <button onClick={exportPng} className="px-2 py-1 text-xs bg-blue-800 text-blue-200 rounded hover:bg-blue-700">PNG</button>
      </div>
    </div>
  );
}
