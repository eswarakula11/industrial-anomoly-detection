/** Knowledge Graph Explorer — Phase 8: full interactive knowledge graph visualization.

Tabs:
  Overview   — summary stats
  Explorer   — interactive Cytoscape.js canvas with detail panels + filters
  Construct  — build graph from upstream analyses
  Review     — review inferred edges
*/

import { useState, useEffect, useCallback, useRef } from "react";
import {
  Network, Play, Loader2, X, Search, Filter, RefreshCw,
  ChevronRight, CheckCircle2, XCircle, Eye, Download,
} from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { CytoscapeGraph } from "@/components/graph/CytoscapeGraph";
import { getStub, postStub, patchStub } from "@/services/api";
import { useAppStore } from "@/stores/appStore";

type Tab = "overview" | "explorer" | "construct" | "review";

const NODE_COLOR_MAP: Record<string, string> = {
  machine: "#3b82f6", component: "#06b6d4", sensor: "#22c55e",
  image_inspection: "#f97316", image_anomaly: "#ef4444",
  sensor_observation: "#10b981", sensor_anomaly: "#ef4444",
  text_report: "#a855f7", symptom: "#eab308", defect: "#f97316",
  failure_mode: "#991b1b", fault_code: "#b91c1c",
  maintenance_action: "#14b8a6", root_cause_candidate: "#f59e0b",
  technical_document: "#6b7280", fusion_result: "#8b5cf6",
};

const EDGE_LEGEND = [
  { style: "solid 2px", color: "#10b981", label: "verified" },
  { style: "dashed 2px", color: "#f59e0b", label: "inferred" },
  { style: "dotted 2px", color: "#ef4444", label: "hypothetical" },
  { style: "solid 3px", color: "#22c55e", label: "confirmed" },
  { style: "dashed 1px", color: "#475569", label: "rejected" },
];

export default function KnowledgeGraphExplorer() {
  const [tab, setTab] = useState<Tab>("explorer");
  const [summary, setSummary] = useState<any>(null);
  const [graphData, setGraphData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [building, setBuilding] = useState(false);
  const [error, setError] = useState("");

  // Explorer state
  const [selectedNode, setSelectedNode] = useState<any>(null);
  const [selectedEdge, setSelectedEdge] = useState<any>(null);
  const [nodeDetail, setNodeDetail] = useState<any>(null);
  const [filters, setFilters] = useState({ nodeType: "", verificationStatus: "", searchQuery: "" });
  const [searchResults, setSearchResults] = useState<any[]>([]);
  const [showLegend, setShowLegend] = useState(true);
  const [showAnalytics, setShowAnalytics] = useState(false);
  const [analytics, setAnalytics] = useState<any>(null);
  const [highlightedNodes, setHighlightedNodes] = useState<Set<string>>(new Set());
  const [buildRuns, setBuildRuns] = useState<any[]>([]);
  const [analysisId, setAnalysisId] = useState("");

  // Construct state
  const [constructConfig, setConstructConfig] = useState({
    image_analysis_id: "", sensor_analysis_id: "",
    text_analysis_id: "", fusion_run_id: "", clear_existing: false,
  });

  // Review state
  const [inferred_edges, setInferredEdges] = useState<any[]>([]);
  const [reviewingEdge, setReviewingEdge] = useState<string | null>(null);
  const [justification, setJustification] = useState("");

  // Load summary on mount
  useEffect(() => {
    loadSummary();
    loadBuildRuns();
    loadInferredEdges();

    const loadAutomatically = async () => {
      setLoading(true);
      setError("");
      try {
        const buildResult: any = await postStub("/graph/build/current-dataset", {});
        const data = buildResult?.data;
        if (data?.status && data.status !== "completed") {
          setError(data.message || "The graph could not be constructed from the uploaded dataset.");
          setGraphData(null);
        } else if (data?.status === "completed") {
          const nodes = (data.nodes || []).map((node: any) => ({
            data: {
              id: node.id,
              label: node.label,
              type: "sensor",
              node_id: node.node_id,
              score: node.mean,
              evidence: `Valid observations: ${node.valid_observations}; missing: ${node.missing_observations}`,
              verification_status: "verified",
            },
          }));
          const edges = (data.edges || []).map((edge: any) => ({
            data: {
              id: edge.id,
              source: edge.source,
              target: edge.target,
              type: edge.method === "pearson" ? "Pearson" : edge.method === "spearman" ? "Spearman" : "Mutual Information",
              confidence: edge.strength,
              evidence: `Weight: ${edge.weight.toFixed(6)}; valid observations: ${edge.valid_observations}`,
              verification_status: "verified",
            },
          }));
          setGraphData({ nodes, edges });
          setAnalysisId(data.scope_id || "");
          useAppStore.getState().setPageCache("knowledge-graph", {
            graphData: { nodes, edges }, summary: data, analysisId: data.scope_id, tab,
          });
        }
      } catch (e: any) {
        if (e?.error?.code !== "NOT_FOUND") {
          setError(e?.error?.message || "Unable to build graph automatically");
        }
      } finally {
        setLoading(false);
      }
    };

    loadAutomatically();
  }, []);

  const loadSummary = async () => {
    try { const res: any = await getStub("/graph/summary"); setSummary(res?.data); }
    catch { setSummary(null); }
  };

  const loadBuildRuns = async () => {
    try { const res: any = await getStub("/graph/build/runs"); setBuildRuns(res?.data ?? []); }
    catch { setBuildRuns([]); }
  };

  const loadInferredEdges = async () => {
    try {
      const res: any = await getStub("/graph/edges?verification_status=inferred&page_size=50");
      setInferredEdges(res?.data?.edges ?? []);
    } catch { setInferredEdges([]); }
  };

  const loadGraph = useCallback(async () => {
    setLoading(true); setError("");
    try {
      const params = new URLSearchParams();
      if (filters.nodeType) params.set("node_types", filters.nodeType);
      if (filters.verificationStatus) params.set("verification_status", filters.verificationStatus);
      params.set("limit", "400");
      if (analysisId.trim()) params.set("analysis_id", analysisId.trim());
      const res: any = await getStub(`/graph?${params.toString()}`);
      setGraphData(res?.data);
    } catch (e: any) { setError(e?.error?.message || "Load failed"); }
    finally { setLoading(false); }
  }, [filters, analysisId]);

  const loadNodeDetail = async (nodeId: string) => {
    try { const res: any = await getStub(`/graph/nodes/${nodeId}`); setNodeDetail(res?.data); }
    catch { setNodeDetail(null); }
  };

  const handleNodeSelect = (nodeData: any) => {
    setSelectedNode(nodeData);
    setSelectedEdge(null);
    if (nodeData?.id) loadNodeDetail(nodeData.id);
  };

  const handleSearch = async () => {
    if (filters.searchQuery.length < 2) return;
    try {
      const res: any = await getStub(`/graph/search?q=${encodeURIComponent(filters.searchQuery)}&limit=20`);
      setSearchResults(res?.data ?? []);
      // Highlight matched nodes
      const ids = new Set((res?.data ?? []).map((n: any) => n.id));
      setHighlightedNodes(ids as Set<string>);
    } catch { setSearchResults([]); }
  };

  const handleExpandNeighbours = async (nodeId: string) => {
    try {
      const res: any = await getStub(`/graph/nodes/${nodeId}/neighbors?depth=1`);
      if (res?.data) {
        const existing = graphData || { nodes: [], edges: [] };
        const existingIds = new Set(existing.nodes.map((n: any) => n.data.id));
        const newNodes = (res.data.nodes || []).filter((n: any) => !existingIds.has(n.data.id));
        const existingEdgeIds = new Set(existing.edges.map((e: any) => e.data.id));
        const newEdges = (res.data.edges || []).filter((e: any) => !existingEdgeIds.has(e.data.id));
        setGraphData({
          nodes: [...existing.nodes, ...newNodes],
          edges: [...existing.edges, ...newEdges],
        });
      }
    } catch (e: any) { setError("Failed to expand neighbours"); }
  };

  const [relationshipMethod, setRelationshipMethod] = useState("pearson");
  const [correlationThreshold, setCorrelationThreshold] = useState(0.5);
  const [graphBuildMeta, setGraphBuildMeta] = useState<any>(null);

  const handleBuild = async () => {
    setBuilding(true); setError("");
    try {
      const params = new URLSearchParams({ threshold: String(correlationThreshold), method: relationshipMethod });
      const result: any = await postStub(`/graph/build/current-dataset?${params.toString()}`, {});
      const data = result?.data;
      if (!data || data.status !== "completed") {
        setGraphData(null);
        setGraphBuildMeta(data || null);
        setError(data?.message || "Graph construction requires a valid uploaded dataset.");
        setTab("explorer");
        return;
      }
      const nodes = (data.nodes || []).map((node: any) => ({
        data: {
          id: node.id,
          label: node.label,
          type: "sensor",
          node_id: node.node_id,
          score: node.mean,
          evidence: `Valid observations: ${node.valid_observations}; missing: ${node.missing_observations}`,
          verification_status: "verified",
        },
      }));
      const edges = (data.edges || []).map((edge: any) => ({
        data: {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          type: relationshipMethod,
          confidence: edge.strength,
          evidence: `Weight: ${edge.weight.toFixed(6)}; valid observations: ${edge.valid_observations}`,
          verification_status: "verified",
        },
      }));
      setGraphData({ nodes, edges });
      setGraphBuildMeta(data);
      setAnalysisId(data.scope_id || "");
      useAppStore.getState().setPageCache("knowledge-graph", {
        graphData: { nodes, edges }, summary: data, analysisId: data.scope_id, tab: "explorer",
      });
      await loadSummary(); await loadBuildRuns();
      setTab("explorer");
    } catch (e: any) { setError(e?.error?.message || "Automatic graph construction failed"); }
    finally { setBuilding(false); }
  };

  const handleReview = async (edgeId: string, action: "confirm" | "reject") => {
    if (!justification.trim()) { setError("Justification is required"); return; }
    try {
      await patchStub(`/graph/edges/${edgeId}/review`, { action, justification });
      setReviewingEdge(null); setJustification(""); await loadInferredEdges(); await loadSummary();
    } catch (e: any) { setError(e?.error?.message || "Review failed"); }
  };

  const handleAnalytics = async () => {
    setShowAnalytics(!showAnalytics);
    if (!analytics) {
      try { const res: any = await getStub("/graph/analytics"); setAnalytics(res?.data); }
      catch { }
    }
  };

  const exportJson = async () => {
    try {
      const res: any = await getStub("/graph?limit=2000");
      const blob = new Blob([JSON.stringify(res?.data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a"); a.href = url; a.download = "knowledge_graph.json"; a.click();
      URL.revokeObjectURL(url);
    } catch { }
  };

  const hasData = summary && summary.total_nodes > 0;

  return (
    <div>
      <PageHeader title="Knowledge Graph Explorer"
        description="Evidence-based knowledge graph built from actual analysis outputs. Explore relationships between machines, anomalies, and evidence." />

      {/* Tab bar */}
      <div className="flex gap-2 border-b border-slate-700 pb-1 mb-4 flex-wrap">
        {([
          { key: "overview", label: "Overview" },
          { key: "explorer", label: "Graph Explorer" },
          { key: "construct", label: "Build Graph" },
          { key: "review", label: "Review Edges" },
        ] as { key: Tab; label: string }[]).map(t => (
          <button key={t.key} onClick={() => setTab(t.key)}
            className={`px-3 py-1.5 text-sm rounded-t transition-colors ${tab === t.key ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"}`}>
            {t.label}
            {t.key === "review" && inferred_edges.length > 0 &&
              <span className="ml-1.5 bg-amber-600 text-xs px-1.5 py-0.5 rounded-full">{inferred_edges.length}</span>}
          </button>
        ))}
      </div>

      {error && <Card className="border-red-700 mb-4"><p className="text-sm text-red-400">{error}</p></Card>}

      {/* ------------------------------------------------------------------ Overview tab */}
      {tab === "overview" && (
        <div className="space-y-4">
          {!hasData ? (
            <EmptyState icon={<Network className="w-12 h-12" />} title="No Graph Data"
              message="Run image, sensor, or text analysis first, then use the Build Graph tab to construct the knowledge graph from your results." />
          ) : (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <Card><div className="text-2xl font-bold text-white">{summary.total_nodes}</div><div className="text-xs text-slate-400">Total Nodes</div></Card>
                <Card><div className="text-2xl font-bold text-white">{summary.total_edges}</div><div className="text-xs text-slate-400">Total Edges</div></Card>
                <Card><div className="text-2xl font-bold text-green-400">{summary.edges_by_verification?.verified || 0}</div><div className="text-xs text-slate-400">Verified</div></Card>
                <Card><div className="text-2xl font-bold text-amber-400">{summary.edges_by_verification?.inferred || 0}</div><div className="text-xs text-slate-400">Inferred</div></Card>
              </div>

              {summary.nodes_by_type && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Nodes by Type</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                    {Object.entries(summary.nodes_by_type).sort((a: any, b: any) => b[1] - a[1]).map(([type, count]: [string, any]) => (
                      <div key={type} className="flex items-center gap-2 text-xs">
                        <div className="w-3 h-3 rounded flex-shrink-0" style={{ backgroundColor: NODE_COLOR_MAP[type] || "#64748b" }} />
                        <span className="text-slate-400 truncate">{type}</span>
                        <span className="text-white ml-auto">{count}</span>
                      </div>
                    ))}
                  </div>
                </Card>
              )}

              {summary.edges_by_type && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Relationships</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                    {Object.entries(summary.edges_by_type).sort((a: any, b: any) => (b[1] as number) - (a[1] as number)).map(([type, count]: [string, any]) => (
                      <div key={type} className="text-xs flex justify-between">
                        <span className="text-slate-400 truncate">{type}</span>
                        <span className="text-white ml-2">{count}</span>
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------------ Explorer tab */}
      {tab === "explorer" && (
        <div className="space-y-4">
          {/* Controls */}
          <Card>
            <div className="flex gap-3 flex-wrap items-end">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Search Nodes</label>
                <div className="flex gap-2">
                  <input value={filters.searchQuery} onChange={e => setFilters({ ...filters, searchQuery: e.target.value })}
                    placeholder="type ≥2 chars..." className="bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200 w-36"
                    onKeyDown={e => e.key === "Enter" && handleSearch()} />
                  <Button variant="secondary" onClick={handleSearch}><Search className="w-4 h-4" /></Button>
                  {highlightedNodes.size > 0 && <Button variant="secondary" onClick={() => { setHighlightedNodes(new Set()); setSearchResults([]); }}>Clear</Button>}
                </div>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Node Type</label>
                <select value={filters.nodeType} onChange={e => setFilters({ ...filters, nodeType: e.target.value })}
                  className="bg-slate-800 border border-slate-700 rounded-lg px-2 py-1.5 text-sm text-slate-200">
                  <option value="">All</option>
                  {Object.keys(NODE_COLOR_MAP).map(t => <option key={t} value={t}>{t}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Status</label>
                <select value={filters.verificationStatus} onChange={e => setFilters({ ...filters, verificationStatus: e.target.value })}
                  className="bg-slate-800 border border-slate-700 rounded-lg px-2 py-1.5 text-sm text-slate-200">
                  <option value="">All</option>
                  {["verified", "inferred", "hypothetical", "confirmed", "rejected"].map(s =>
                    <option key={s} value={s}>{s}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Analysis ID</label>
                <input value={analysisId} onChange={e => setAnalysisId(e.target.value)}
                  placeholder="optional" className="bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200"
                  onKeyDown={e => e.key === "Enter" && loadGraph()} />
              </div>
              <Button onClick={loadGraph} disabled={loading}>{loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />} Load</Button>
              <Button variant="secondary" onClick={handleAnalytics}>Analytics</Button>
              <Button variant="secondary" onClick={() => setShowLegend(!showLegend)}>Legend</Button>
              <Button variant="secondary" onClick={exportJson}><Download className="w-4 h-4" /></Button>
            </div>
          </Card>

          {/* Main area */}
          <div className="flex gap-4" style={{ height: "calc(100vh - 340px)", minHeight: 400 }}>
            {/* Canvas */}
            <div className="flex-1 min-h-0">
              {!graphData ? (
                <EmptyState icon={<Network className="w-12 h-12" />} title="Load the Graph"
                  message='Click "Load" to fetch graph data. Run Build Graph first if no data exists.' />
              ) : (
                <CytoscapeGraph
                  data={graphData}
                  layout="cose-bilkent"
                  onNodeSelect={handleNodeSelect}
                  onEdgeSelect={nd => { setSelectedEdge(nd); setSelectedNode(null); setNodeDetail(null); }}
                  highlightedNodeIds={highlightedNodes}
                />
              )}
            </div>

            {/* Right panel */}
            <div className="w-80 flex-shrink-0 overflow-y-auto space-y-3">
              {/* Search results */}
              {searchResults.length > 0 && (
                <Card>
                  <h3 className="text-xs font-semibold text-slate-300 mb-2">Search Results ({searchResults.length})</h3>
                  {searchResults.map((r: any) => (
                    <div key={r.id} className="text-xs py-1 cursor-pointer hover:text-white text-slate-400"
                      onClick={() => { setHighlightedNodes(new Set([r.id])); handleNodeSelect(r); }}>
                      <span className="text-slate-300">{r.label}</span> <span className="text-slate-600">{r.type}</span>
                    </div>
                  ))}
                </Card>
              )}

              {/* Node detail */}
              {selectedNode && (
                <Card>
                  <div className="flex justify-between items-start mb-2">
                    <h3 className="text-xs font-semibold text-slate-300">Node Detail</h3>
                    <div className="flex gap-1">
                      {selectedNode.id && <button onClick={() => handleExpandNeighbours(selectedNode.id)}
                        className="px-1.5 py-0.5 text-[10px] bg-blue-800 text-blue-200 rounded hover:bg-blue-700">Expand</button>}
                      <button onClick={() => setSelectedNode(null)} className="text-slate-500 hover:text-white"><X className="w-3.5 h-3.5" /></button>
                    </div>
                  </div>
                  <div className="space-y-1 text-xs">
                    <Row label="Type" value={selectedNode.type} color={NODE_COLOR_MAP[selectedNode.type]} />
                    <Row label="Label" value={selectedNode.label} />
                    <Row label="Record ID" value={selectedNode.record_id} />
                    <Row label="Source" value={selectedNode.source_file} />
                    <Row label="Verification" value={selectedNode.verification_status} />
                    {selectedNode.score !== null && selectedNode.score !== undefined && <Row label="Score" value={selectedNode.score?.toFixed(4)} />}
                    {selectedNode.prediction && <Row label="Prediction" value={selectedNode.prediction} />}
                    <Row label="Evidence" value={selectedNode.evidence} />
                  </div>
                  {nodeDetail?.connections && nodeDetail.connections.length > 0 && (
                    <div className="mt-2 pt-2 border-t border-slate-800">
                      <p className="text-[10px] text-slate-500 mb-1">Connections ({nodeDetail.connections.length})</p>
                      {nodeDetail.connections.slice(0, 6).map((c: any, i: number) => (
                        <div key={i} className="text-[10px] text-slate-500 flex gap-1">
                          <span className={c.direction === "outgoing" ? "text-blue-400" : "text-green-400"}>→</span>
                          <span>{c.type}</span>
                          <span className="text-slate-600">{c.other_node_label?.slice(0, 20)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </Card>
              )}

              {/* Edge detail */}
              {selectedEdge && (
                <Card>
                  <div className="flex justify-between items-start mb-2">
                    <h3 className="text-xs font-semibold text-slate-300">Edge Detail</h3>
                    <button onClick={() => setSelectedEdge(null)} className="text-slate-500 hover:text-white"><X className="w-3.5 h-3.5" /></button>
                  </div>
                  <div className="space-y-1 text-xs">
                    <Row label="Type" value={selectedEdge.type} />
                    <Row label="Verification" value={selectedEdge.verification_status} />
                    <Row label="Evidence" value={selectedEdge.evidence} />
                    <Row label="Provenance" value={selectedEdge.provenance} />
                  </div>
                </Card>
              )}

              {/* Analytics */}
              {showAnalytics && analytics && (
                <Card>
                  <h3 className="text-xs font-semibold text-slate-300 mb-2">Graph Analytics</h3>
                  <div className="space-y-1 text-xs">
                    <Row label="Nodes" value={analytics.n_nodes} />
                    <Row label="Edges" value={analytics.n_edges} />
                    <Row label="Components" value={analytics.connected_components} />
                    {analytics.top_degree_centrality?.length > 0 && (
                      <div className="mt-2">
                        <p className="text-slate-500 mb-1 text-[10px]">Top degree centrality:</p>
                        {analytics.top_degree_centrality.slice(0, 5).map((d: any, i: number) => (
                          <div key={i} className="text-slate-400 text-[10px]">{d.label?.slice(0, 20) || d.node_id.slice(0, 8)}: {d.score}</div>
                        ))}
                      </div>
                    )}
                    <p className="text-[10px] text-slate-600 mt-2 italic">{analytics.disclaimer}</p>
                  </div>
                </Card>
              )}

              {/* Legend */}
              {showLegend && (
                <Card>
                  <h3 className="text-xs font-semibold text-slate-300 mb-2">Legend</h3>
                  <p className="text-[10px] text-slate-500 mb-1">Node Types:</p>
                  <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 mb-2">
                    {Object.entries(NODE_COLOR_MAP).map(([type, color]) => (
                      <div key={type} className="flex items-center gap-1 text-[10px] text-slate-400">
                        <div className="w-2.5 h-2.5 rounded-sm flex-shrink-0" style={{ backgroundColor: color }} />
                        {type.replace(/_/g, " ")}
                      </div>
                    ))}
                  </div>
                  <p className="text-[10px] text-slate-500 mb-1">Edge Styles:</p>
                  {EDGE_LEGEND.map(e => (
                    <div key={e.label} className="flex items-center gap-2 text-[10px] text-slate-400">
                      <div className="w-6" style={{ borderTop: e.style, borderTopColor: e.color, borderTopStyle: e.style.includes("dashed") ? "dashed" : e.style.includes("dotted") ? "dotted" : "solid", borderTopWidth: 2 }} />
                      {e.label}
                    </div>
                  ))}
                </Card>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ------------------------------------------------------------------ Construct tab */}
      {tab === "construct" && (
        <div className="space-y-4">
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-3">Build Knowledge Graph</h3>
            <p className="text-xs text-slate-500 mb-4">The graph is constructed automatically from the currently uploaded dataset using real numeric relationships.</p>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Relationship Method</label>
                <select value={relationshipMethod} onChange={(e) => setRelationshipMethod(e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200">
                  <option value="pearson">Pearson correlation</option>
                  <option value="spearman">Spearman correlation</option>
                  <option value="mutual_information">Mutual information</option>
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Correlation Threshold</label>
                <input type="number" min="0" max="1" step="0.05" value={correlationThreshold}
                  onChange={(e) => setCorrelationThreshold(parseFloat(e.target.value) || 0)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200" />
              </div>
              <div className="text-xs text-slate-400">
                <label className="block mb-1">Relationship Strength</label>
                <div className="rounded-lg border border-slate-700 px-3 py-2 text-slate-300">{correlationThreshold.toFixed(2)} minimum absolute weight</div>
              </div>
            </div>
            <div className="mt-3 flex items-center gap-3">
              <label className="flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
                <input type="checkbox" checked={constructConfig.clear_existing}
                  onChange={e => setConstructConfig({ ...constructConfig, clear_existing: e.target.checked })}
                  className="rounded" />
                Clear existing nodes/edges from these analyses before building
              </label>
            </div>
            <div className="mt-4">
              <Button onClick={handleBuild} disabled={building}>
                {building ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Building...</> : <><Play className="w-4 h-4 inline mr-1" /> Build from Current Dataset</>}
              </Button>
            </div>
          </Card>

          {buildRuns.length > 0 && (
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">Build History</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead><tr className="text-slate-400 border-b border-slate-700">
                    <th className="text-left py-1 px-2">Status</th>
                    <th className="text-left py-1 px-2">Analysis / Scope ID</th>
                    <th className="text-right py-1 px-2">Nodes</th>
                    <th className="text-right py-1 px-2">Edges</th>
                    <th className="text-right py-1 px-2">Dups</th>
                    <th className="text-left py-1 px-2">Created</th>
                    <th className="text-left py-1 px-2">Action</th>
                    <th className="text-left py-1 px-2">Warnings</th>
                  </tr></thead>
                  <tbody>
                    {buildRuns.map((r, i) => (
                      <tr key={i} className="border-b border-slate-800 text-slate-300">
                        <td className="py-1 px-2"><span className={`px-1.5 py-0.5 rounded text-[10px] ${r.status === "completed" ? "bg-green-900 text-green-300" : r.status === "failed" ? "bg-red-900 text-red-300" : "bg-blue-900 text-blue-300"}`}>{r.status}</span></td>
                        <td className="py-1 px-2 font-mono text-slate-400">{r.scope_id || "—"}</td>
                        <td className="text-right py-1 px-2">{r.n_nodes_created}</td>
                        <td className="text-right py-1 px-2">{r.n_edges_created}</td>
                        <td className="text-right py-1 px-2 text-slate-500">{r.n_duplicates_skipped}</td>
                        <td className="py-1 px-2 text-slate-500">{r.created_at?.slice(0, 19)}</td>
                        <td className="py-1 px-2">
                          {r.status === "completed" && r.scope_id && (
                            <button
                              className="text-xs text-blue-400 hover:text-blue-300"
                              onClick={async () => {
                                setAnalysisId(String(r.scope_id));
                                const params = new URLSearchParams({ limit: "400", analysis_id: String(r.scope_id) });
                                const graphRes: any = await getStub(`/graph?${params.toString()}`);
                                setGraphData(graphRes?.data);
                                setTab("explorer");
                              }}
                            >View Graph</button>
                          )}
                        </td>
                        <td className="py-1 px-2 text-amber-400">{r.warnings?.length > 0 ? `${r.warnings.length} warnings` : ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------------ Review tab */}
      {tab === "review" && (
        <div className="space-y-4">
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-2">Review Inferred Edges</h3>
            <p className="text-xs text-slate-500 mb-3">
              Inferred edges are created by models or rules — they have not been human-confirmed.
              Review them to promote to "verified" or demote to "rejected". Justification is mandatory.
            </p>
            {inferred_edges.length === 0 ? (
              <p className="text-sm text-slate-500">No inferred edges to review.</p>
            ) : (
              <div className="space-y-2">
                {inferred_edges.map((e: any, i: number) => (
                  <div key={i} className="bg-slate-900 rounded-lg p-3 border border-slate-800">
                    <div className="flex justify-between items-start">
                      <div>
                        <span className="text-sm text-white">{e.type}</span>
                        <span className="text-xs text-slate-500 ml-2">inferred</span>
                        <p className="text-xs text-slate-400 mt-1">{e.evidence || "No evidence text"}</p>
                        <p className="text-xs text-slate-600">{e.provenance}</p>
                      </div>
                      {reviewingEdge !== e.id && (
                        <div className="flex gap-1">
                          <button onClick={() => { setReviewingEdge(e.id); setJustification(""); }}
                            className="px-2 py-1 text-xs bg-slate-700 text-slate-300 rounded hover:bg-slate-600">Review</button>
                        </div>
                      )}
                    </div>
                    {reviewingEdge === e.id && (
                      <div className="mt-2 pt-2 border-t border-slate-800">
                        <label className="text-xs text-slate-400 block mb-1">Justification (required)</label>
                        <input value={justification} onChange={ev => setJustification(ev.target.value)}
                          placeholder="Explain why you confirm or reject this relationship"
                          className="w-full bg-slate-800 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 mb-2" />
                        <div className="flex gap-2">
                          <button onClick={() => handleReview(e.id, "confirm")} disabled={!justification.trim()}
                            className="flex items-center gap-1 px-2 py-1 text-xs bg-green-900 text-green-300 rounded hover:bg-green-800 disabled:opacity-50">
                            <CheckCircle2 className="w-3 h-3" /> Confirm
                          </button>
                          <button onClick={() => handleReview(e.id, "reject")} disabled={!justification.trim()}
                            className="flex items-center gap-1 px-2 py-1 text-xs bg-red-900 text-red-300 rounded hover:bg-red-800 disabled:opacity-50">
                            <XCircle className="w-3 h-3" /> Reject
                          </button>
                          <button onClick={() => setReviewingEdge(null)}
                            className="px-2 py-1 text-xs text-slate-400 hover:text-white">Cancel</button>
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  );
}

function Row({ label, value, color }: { label: string; value: any; color?: string }) {
  if (!value && value !== 0) return null;
  return (
    <div className="flex justify-between gap-2">
      <span className="text-slate-500 flex-shrink-0">{label}:</span>
      <span className="text-slate-300 text-right break-all flex items-center gap-1">
        {color && <div className="w-2 h-2 rounded-sm flex-shrink-0" style={{ backgroundColor: color }} />}
        {String(value).slice(0, 80)}
      </span>
    </div>
  );
}
