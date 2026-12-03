/**
 * Explainability (XAI) — Phase 10
 *
 * Tabs:
 *   1. Image    — Grad-CAM heatmap / PatchCore anomaly map
 *   2. Sensor   — SHAP feature contributions bar chart
 *   3. Text     — NER entity highlighting with source spans
 *   4. Graph    — BFS subgraph or GNNExplainer important subgraph
 *   5. History  — All persisted explanations
 *
 * Scientific disclaimers:
 *   - Heatmaps show model attention, not confirmed defect boundaries
 *   - SHAP values describe statistical contribution, not physical causation
 *   - Graph proximity ≠ causation
 *   - Incompatible method/model combos show clear error state
 */

import { useState, useEffect } from "react";
import {
  Brain, Image as ImageIcon, Cpu, FileText, Share2, History,
  Loader2, AlertTriangle, Info, ChevronDown, ChevronRight,
  CheckCircle2, XCircle,
} from "lucide-react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
} from "recharts";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { ProtectedImage } from "@/components/auth/ProtectedImage";
import { EmptyState } from "@/components/empty-state/EmptyState";
import {
  getXaiSummary,
  explainImage,
  explainSensor,
  explainText,
  explainGraph,
  listExplanations,
} from "@/services/api";
import type {
  XaiSummary,
  ImageExplainResult,
  SensorExplainResult,
  TextExplainResult,
  GraphExplainResult,
  XaiExplanation,
  AnnotatedSegment,
} from "@/types";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TABS = [
  { id: "image", label: "Image", icon: ImageIcon },
  { id: "sensor", label: "Sensor", icon: Cpu },
  { id: "text", label: "Text", icon: FileText },
  { id: "graph", label: "Graph / GNN", icon: Share2 },
  { id: "history", label: "History", icon: History },
];

const ENTITY_COLORS: Record<string, string> = {
  machine: "#3b82f6",
  component: "#06b6d4",
  fault: "#ef4444",
  symptom: "#eab308",
  failure_mode: "#991b1b",
  maintenance_action: "#14b8a6",
  possible_cause: "#f59e0b",
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

function DisclaimerBox({ text }: { text: string }) {
  return (
    <div className="flex items-start gap-2 bg-amber-950/40 border border-amber-800/50 rounded-lg px-3 py-2 text-xs text-amber-300">
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
      <span>{text}</span>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  if (status === "ok") return <span className="text-xs bg-green-900/50 text-green-300 px-2 py-0.5 rounded">ok</span>;
  if (status === "incompatible") return <span className="text-xs bg-orange-900/50 text-orange-300 px-2 py-0.5 rounded">incompatible</span>;
  if (status === "error") return <span className="text-xs bg-red-900/50 text-red-300 px-2 py-0.5 rounded">error</span>;
  if (status === "not_found") return <span className="text-xs bg-slate-700 text-slate-400 px-2 py-0.5 rounded">not found</span>;
  if (status === "unavailable") return <span className="text-xs bg-slate-700 text-slate-400 px-2 py-0.5 rounded">unavailable</span>;
  return <span className="text-xs bg-slate-700 text-slate-400 px-2 py-0.5 rounded">{status}</span>;
}

function IdInput({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
}) {
  return (
    <div>
      <label className="text-xs text-slate-400 block mb-1">{label}</label>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-blue-600"
      />
    </div>
  );
}

function MethodSelect({
  options,
  value,
  onChange,
}: {
  options: { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div>
      <label className="text-xs text-slate-400 block mb-1">Method</label>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>{o.label}</option>
        ))}
      </select>
    </div>
  );
}

function ErrorOrIncompat({ result }: { result: { status: string; message?: string; compatible_methods?: string[] } }) {
  return (
    <Card className="border-orange-800">
      <div className="flex items-start gap-2">
        {result.status === "incompatible"
          ? <XCircle className="w-5 h-5 text-orange-400 shrink-0 mt-0.5" />
          : <AlertTriangle className="w-5 h-5 text-red-400 shrink-0 mt-0.5" />
        }
        <div>
          <p className="text-sm text-slate-200 mb-1">
            {result.status === "incompatible" ? "Method not compatible with this model" : "Error"}
          </p>
          <p className="text-xs text-slate-400">{result.message}</p>
          {result.compatible_methods && result.compatible_methods.length > 0 && (
            <p className="text-xs text-slate-500 mt-1">
              Compatible methods: {result.compatible_methods.join(", ")}
            </p>
          )}
        </div>
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Overview card
// ---------------------------------------------------------------------------

function XaiOverview({ summary }: { summary: XaiSummary }) {
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      <Card>
        <p className="text-xs text-slate-500 mb-1">Total Explanations</p>
        <p className="text-2xl font-bold text-slate-200">{summary.total_explanations}</p>
      </Card>
      {Object.entries(summary.by_method).slice(0, 3).map(([method, count]) => (
        <Card key={method}>
          <p className="text-xs text-slate-500 mb-1">{method}</p>
          <p className="text-2xl font-bold text-slate-200">{count}</p>
        </Card>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Image
// ---------------------------------------------------------------------------

function ImageTab() {
  const [modelRunId, setModelRunId] = useState("");
  const [recordId, setRecordId] = useState("");
  const [method, setMethod] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ImageExplainResult | null>(null);
  const [error, setError] = useState("");

  const handleExplain = async () => {
    if (!recordId.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await explainImage({
        model_run_id: modelRunId.trim(),
        record_id: recordId.trim(),
        method,
      });
      if (res.status === "ok" && res.data) {
        setResult(res.data);
      } else {
        setError("Request failed");
      }
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Explanation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Image Explanation</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
          <IdInput label="Model Run ID" value={modelRunId} onChange={setModelRunId}
            placeholder="UUID of a completed image ModelRun" />
          <IdInput label="Record ID" value={recordId} onChange={setRecordId}
            placeholder="source_record_id of the image" />
          <MethodSelect
            value={method}
            onChange={setMethod}
            options={[
              { value: "auto", label: "Auto (detect from model)" },
              { value: "grad_cam", label: "Grad-CAM (CNN classifiers)" },
              { value: "anomaly_map", label: "Anomaly Map (PatchCore)" },
            ]}
          />
        </div>
        <div className="mt-3">
          <Button onClick={handleExplain} disabled={loading || !recordId.trim()}>
            {loading ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Generating...</> : "Generate Explanation"}
          </Button>
        </div>
      </Card>

      {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

      {result && result.status !== "ok" && <ErrorOrIncompat result={result} />}

      {result && result.status === "ok" && (
        <div className="space-y-4">
          <Card>
            <div className="flex items-center justify-between flex-wrap gap-2 mb-3">
              <div className="flex items-center gap-2">
                <StatusBadge status={result.status} />
                <span className="text-xs text-slate-400">Method: <span className="text-slate-200">{result.method}</span></span>
                {result.model_name && (
                  <span className="text-xs text-slate-400">Model: <span className="text-slate-200">{result.model_name}</span></span>
                )}
              </div>
              {result.explanation_id && (
                <span className="text-xs text-slate-600 font-mono">{result.explanation_id.slice(0, 12)}…</span>
              )}
            </div>

            {/* Side-by-side image comparison */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {result.image_path && (
                <div>
                  <p className="text-xs text-slate-500 mb-1 text-center">Original Image</p>
                  <div className="bg-slate-900 rounded-lg flex items-center justify-center min-h-32 overflow-hidden">
                    <ProtectedImage
                      src={`/uploads/${result.image_path.split("uploads/").pop()?.replace(/\\/g, "/") || ""}`}
                      alt="Original"
                      className="max-h-64 max-w-full object-contain"
                    />
                  </div>
                </div>
              )}
              {(result.gradcam_url || result.anomaly_map_url) && (
                <div>
                  <p className="text-xs text-slate-500 mb-1 text-center">
                    {result.method === "grad_cam" ? "Grad-CAM Heatmap" : "Anomaly Map"}
                  </p>
                  <div className="bg-slate-900 rounded-lg flex items-center justify-center min-h-32 overflow-hidden">
                    <ProtectedImage
                      src={result.gradcam_url || result.anomaly_map_url}
                      alt="Explanation heatmap"
                      className="max-h-64 max-w-full object-contain"
                    />
                  </div>
                </div>
              )}
            </div>

            {result.target_class != null && (
              <p className="text-xs text-slate-500 mt-2">Target class: {result.target_class}</p>
            )}
          </Card>

          <DisclaimerBox text={result.disclaimer || "This heatmap shows model attention, not confirmed physical defect locations."} />

          {result.description && (
            <Card>
              <div className="flex items-start gap-2">
                <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
                <p className="text-xs text-slate-400">{result.description}</p>
              </div>
            </Card>
          )}
        </div>
      )}

      {!result && !loading && (
        <EmptyState
          icon={<ImageIcon className="w-12 h-12" />}
          title="No Image Explanation Yet"
          message="Run image analysis first (Image Anomaly Detection page), then paste the model run ID and record ID above."
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Sensor
// ---------------------------------------------------------------------------

function SensorTab() {
  const [modelRunId, setModelRunId] = useState("");
  const [recordId, setRecordId] = useState("");
  const [method, setMethod] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<SensorExplainResult | null>(null);
  const [error, setError] = useState("");

  const handleExplain = async () => {
    if (!recordId.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await explainSensor({
        model_run_id: modelRunId.trim(),
        record_id: recordId.trim(),
        method,
      });
      if (res.status === "ok" && res.data) setResult(res.data);
      else setError("Request failed");
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Explanation failed");
    } finally {
      setLoading(false);
    }
  };

  const contributions = result?.feature_contributions ?? [];
  const chartData = contributions.slice(0, 15).map((c) => ({
    name: c.feature,
    value: Math.abs(c.shap_value ?? c.importance ?? 0),
    raw: c.shap_value ?? c.importance ?? 0,
    sensor_value: c.sensor_value,
  }));

  return (
    <div className="space-y-5">
      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Sensor Feature Attribution</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
          <IdInput label="Model Run ID" value={modelRunId} onChange={setModelRunId}
            placeholder="UUID of a completed sensor ModelRun" />
          <IdInput label="Record ID" value={recordId} onChange={setRecordId}
            placeholder="source_record_id of a SensorRecord" />
          <MethodSelect
            value={method}
            onChange={setMethod}
            options={[
              { value: "auto", label: "Auto" },
              { value: "shap_tree", label: "SHAP Tree (IF / RF)" },
              { value: "shap_kernel", label: "SHAP Kernel (Autoencoder)" },
              { value: "permutation_importance", label: "Permutation importance" },
            ]}
          />
        </div>
        <div className="mt-3">
          <Button onClick={handleExplain} disabled={loading || !recordId.trim()}>
            {loading ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Computing...</> : "Generate Explanation"}
          </Button>
        </div>
      </Card>

      {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

      {result && result.status !== "ok" && <ErrorOrIncompat result={result} />}

      {result && result.status === "ok" && (
        <div className="space-y-4">
          <Card>
            <div className="flex items-center gap-2 mb-3 flex-wrap">
              <StatusBadge status={result.status} />
              <span className="text-xs text-slate-400">Method: <span className="text-slate-200">{result.method}</span></span>
              <span className="text-xs text-slate-400">Model: <span className="text-slate-200">{result.model_name}</span></span>
            </div>

            {chartData.length > 0 ? (
              <div>
                <p className="text-xs text-slate-500 mb-2">Feature contributions (sorted by magnitude)</p>
                <ResponsiveContainer width="100%" height={Math.max(180, chartData.length * 28)}>
                  <BarChart data={chartData} layout="vertical" margin={{ left: 100, right: 20 }}>
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="name" tick={{ fontSize: 11 }} width={100} />
                    <Tooltip
                      formatter={(value: number, _name: string, props: { payload?: { raw?: number; sensor_value?: number } }) => {
                        const payload = props.payload || {};
                        return [`${payload.raw?.toFixed(5) ?? value.toFixed(5)}`, "Contribution"];
                      }}
                    />
                    <Bar dataKey="value" radius={[0, 3, 3, 0]}>
                      {chartData.map((entry) => (
                        <Cell
                          key={entry.name}
                          fill={(entry.raw ?? 0) >= 0 ? "#ef4444" : "#22c55e"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
                <div className="flex gap-4 mt-2 text-xs text-slate-500">
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-red-500 inline-block" /> Increases anomaly score</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-green-500 inline-block" /> Decreases anomaly score</span>
                </div>
              </div>
            ) : (
              <p className="text-sm text-slate-500">No feature contributions available.</p>
            )}
          </Card>

          <DisclaimerBox text={result.disclaimer || "Feature contributions describe statistical patterns — not physical causation."} />

          {result.note && (
            <div className="flex items-start gap-2 bg-blue-950/40 border border-blue-800/40 rounded-lg px-3 py-2 text-xs text-blue-300">
              <Info className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{result.note}</span>
            </div>
          )}
        </div>
      )}

      {!result && !loading && (
        <EmptyState
          icon={<Cpu className="w-12 h-12" />}
          title="No Sensor Explanation Yet"
          message="Run sensor anomaly detection first, then paste the model run ID and record ID above."
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Text
// ---------------------------------------------------------------------------

function AnnotatedText({ segments }: { segments: AnnotatedSegment[] }) {
  if (!segments || segments.length === 0) return null;
  return (
    <p className="text-sm text-slate-300 leading-relaxed font-mono whitespace-pre-wrap">
      {segments.map((seg, i) => {
        if (!seg.entity_type) {
          return <span key={i}>{seg.text}</span>;
        }
        const color = ENTITY_COLORS[seg.entity_type] || "#a855f7";
        return (
          <span
            key={i}
            style={{ backgroundColor: color + "33", borderBottom: `2px solid ${color}` }}
            className="rounded px-0.5 mx-0.5"
            title={`${seg.entity_type}${seg.confidence != null ? ` (${(seg.confidence * 100).toFixed(0)}%)` : ""}`}
          >
            {seg.text}
          </span>
        );
      })}
    </p>
  );
}

function TextTab() {
  const [recordId, setRecordId] = useState("");
  const [modelRunId, setModelRunId] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<TextExplainResult | null>(null);
  const [error, setError] = useState("");

  const handleExplain = async () => {
    if (!recordId.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await explainText({
        record_id: recordId.trim(),
        model_run_id: modelRunId.trim() || undefined,
        method: "entity_highlight",
      });
      if (res.status === "ok" && res.data) setResult(res.data);
      else setError("Request failed");
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Explanation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Text Entity Highlighting</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 items-end">
          <IdInput label="Record ID" value={recordId} onChange={setRecordId}
            placeholder="source_record_id of a TextRecord" />
          <IdInput label="Model Run ID (optional)" value={modelRunId} onChange={setModelRunId}
            placeholder="Leave blank for NER entity highlight" />
        </div>
        <div className="mt-3">
          <Button onClick={handleExplain} disabled={loading || !recordId.trim()}>
            {loading ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Extracting...</> : "Generate Explanation"}
          </Button>
        </div>
      </Card>

      {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

      {result && result.status !== "ok" && <ErrorOrIncompat result={result} />}

      {result && result.status === "ok" && (
        <div className="space-y-4">
          <Card>
            <div className="flex items-center gap-2 mb-3 flex-wrap">
              <StatusBadge status={result.status} />
              <span className="text-xs text-slate-400">Method: entity_highlight</span>
              <span className="text-xs text-slate-400">{result.n_entities} entities</span>
            </div>

            {result.annotated_segments && result.annotated_segments.length > 0 ? (
              <div>
                <p className="text-xs text-slate-500 mb-2">Annotated text (hover entities for type):</p>
                <div className="bg-slate-900/60 rounded-lg p-3">
                  <AnnotatedText segments={result.annotated_segments} />
                </div>
              </div>
            ) : result.text_content ? (
              <p className="text-sm text-slate-300 font-mono whitespace-pre-wrap">{result.text_content}</p>
            ) : null}

            {/* Entity legend */}
            {result.entities && result.entities.length > 0 && (
              <div className="mt-3 pt-3 border-t border-slate-800">
                <p className="text-xs text-slate-500 mb-2">Extracted entities:</p>
                <div className="flex flex-wrap gap-1.5">
                  {result.entities.map((e, i) => {
                    const color = ENTITY_COLORS[e.entity_type] || "#a855f7";
                    return (
                      <span
                        key={i}
                        style={{ backgroundColor: color + "33", borderColor: color }}
                        className="text-xs px-2 py-0.5 rounded border"
                      >
                        <span style={{ color }}>{e.entity_type}</span>
                        <span className="text-slate-300 ml-1">{e.entity_text}</span>
                        {e.confidence != null && (
                          <span className="text-slate-500 ml-1">({(e.confidence * 100).toFixed(0)}%)</span>
                        )}
                      </span>
                    );
                  })}
                </div>
              </div>
            )}
          </Card>

          {/* Entity type legend */}
          <Card>
            <p className="text-xs text-slate-500 mb-2">Entity type colour legend:</p>
            <div className="flex flex-wrap gap-2">
              {Object.entries(ENTITY_COLORS).map(([type, color]) => (
                <span key={type} className="flex items-center gap-1 text-xs text-slate-400">
                  <span className="w-3 h-3 rounded inline-block" style={{ backgroundColor: color }} />
                  {type}
                </span>
              ))}
            </div>
          </Card>

          <DisclaimerBox text={result.disclaimer || "Extracted entities are model predictions — they do not prove described failures occurred."} />
        </div>
      )}

      {!result && !loading && (
        <EmptyState
          icon={<FileText className="w-12 h-12" />}
          title="No Text Explanation Yet"
          message="Run text analysis first (Text Analysis page), then paste the record ID above."
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Graph / GNN
// ---------------------------------------------------------------------------

function GraphTab() {
  const [analysisId, setAnalysisId] = useState("");
  const [nodeId, setNodeId] = useState("");
  const [method, setMethod] = useState("subgraph");
  const [modelRunId, setModelRunId] = useState("");
  const [maxDepth, setMaxDepth] = useState(2);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<GraphExplainResult | null>(null);
  const [error, setError] = useState("");
  const [expandedPath, setExpandedPath] = useState<number | null>(null);

  const handleExplain = async () => {
    if (!analysisId.trim() || !nodeId.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await explainGraph({
        analysis_id: analysisId.trim(),
        node_id: nodeId.trim(),
        method,
        model_run_id: modelRunId.trim() || undefined,
        max_depth: maxDepth,
      });
      if (res.status === "ok" && res.data) setResult(res.data);
      else setError("Request failed");
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Explanation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Info about Cytoscape integration */}
      <div className="flex items-start gap-2 bg-blue-950/40 border border-blue-800/40 rounded-lg px-3 py-2 text-xs text-blue-300">
        <Info className="w-4 h-4 shrink-0 mt-0.5" />
        <span>
          Graph explanations identify the important subgraph for a node.
          Use the <strong>Knowledge Graph Explorer</strong> to visually explore the highlighted neighbourhood.
          Paste the analysis ID and target node ID from the Knowledge Graph Explorer below.
        </span>
      </div>

      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Graph / GNN Explanation</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <IdInput label="Analysis ID" value={analysisId} onChange={setAnalysisId}
            placeholder="Graph analysis_id (from Knowledge Graph Explorer)" />
          <IdInput label="Target Node ID" value={nodeId} onChange={setNodeId}
            placeholder="Node UUID or node_id string" />
          <MethodSelect
            value={method}
            onChange={setMethod}
            options={[
              { value: "subgraph", label: "Subgraph (BFS — always available)" },
              { value: "gnn_explainer", label: "GNNExplainer (requires trained GNN)" },
            ]}
          />
          <div>
            <label className="text-xs text-slate-400 block mb-1">BFS Depth (subgraph)</label>
            <input
              type="number" min={1} max={4} value={maxDepth}
              onChange={(e) => setMaxDepth(parseInt(e.target.value) || 2)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
          {method === "gnn_explainer" && (
            <IdInput label="GNN Model Run ID (required)" value={modelRunId} onChange={setModelRunId}
              placeholder="UUID of a trained GNN ModelRun" />
          )}
        </div>
        <div className="mt-3">
          <Button onClick={handleExplain} disabled={loading || !analysisId.trim() || !nodeId.trim()}>
            {loading ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Explaining...</> : "Generate Explanation"}
          </Button>
        </div>
      </Card>

      {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

      {result && result.status !== "ok" && <ErrorOrIncompat result={result} />}

      {result && result.status === "ok" && (
        <div className="space-y-4">
          {/* Summary */}
          <Card>
            <div className="flex items-center gap-3 flex-wrap mb-3">
              <StatusBadge status={result.status} />
              <span className="text-xs text-slate-400">Method: <span className="text-slate-200">{result.method}</span></span>
              {result.n_subgraph_nodes != null && (
                <span className="text-xs text-slate-400">{result.n_subgraph_nodes} nodes / {result.n_subgraph_edges} edges in subgraph</span>
              )}
            </div>

            {/* Important nodes */}
            {result.nodes && result.nodes.length > 0 && (
              <div className="mb-4">
                <p className="text-xs text-slate-500 mb-2">Subgraph nodes (sorted by importance):</p>
                <div className="space-y-1">
                  {result.nodes
                    .sort((a, b) => b.importance_score - a.importance_score)
                    .slice(0, 10)
                    .map((n) => (
                      <div key={n.id} className={`flex items-center gap-2 text-xs py-0.5 px-2 rounded ${n.is_target ? "bg-amber-900/40 border border-amber-700/50" : "bg-slate-800/40"}`}>
                        <span className="text-slate-500 w-10 text-right font-mono">{n.importance_score.toFixed(3)}</span>
                        <span className="text-slate-300 font-medium">{n.label}</span>
                        <span className="text-slate-500">{n.type}</span>
                        {n.is_target && <span className="text-amber-400 text-xs ml-auto">target</span>}
                      </div>
                    ))}
                </div>
              </div>
            )}

            {/* GNNExplainer node importances */}
            {result.node_importances && result.node_importances.length > 0 && (
              <div className="mb-4">
                <p className="text-xs text-slate-500 mb-2">GNNExplainer node importances (top 10):</p>
                <div className="space-y-1">
                  {result.node_importances.slice(0, 10).map((n, i) => (
                    <div key={i} className="flex items-center gap-2 text-xs bg-slate-800/40 py-0.5 px-2 rounded">
                      <span className="text-slate-500 w-10 text-right font-mono">{n.importance.toFixed(4)}</span>
                      <span className="text-slate-300">{n.label || n.node_uuid.slice(0, 12)}</span>
                      <span className="text-slate-500">{n.node_type}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Evidence paths */}
            {result.evidence_paths && result.evidence_paths.length > 0 && (
              <div>
                <p className="text-xs text-slate-500 mb-2">Evidence paths to anomaly nodes:</p>
                {result.evidence_paths.map((ep, i) => (
                  <div key={i} className="mb-1">
                    <button
                      onClick={() => setExpandedPath(expandedPath === i ? null : i)}
                      className="flex items-center gap-1 text-xs text-slate-500 hover:text-slate-300"
                    >
                      {expandedPath === i ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                      Path {i + 1} ({ep.length} hop{ep.length !== 1 ? "s" : ""})
                    </button>
                    {expandedPath === i && (
                      <div className="flex items-center flex-wrap gap-1 ml-4 mt-1">
                        {ep.path.map((step, j) => (
                          <span key={j} className="flex items-center gap-1">
                            <span className="bg-slate-700 text-slate-300 text-xs px-1.5 py-0.5 rounded">
                              {step.label} <span className="text-slate-500">({step.type})</span>
                            </span>
                            {j < ep.path.length - 1 && <span className="text-slate-600 text-xs">→</span>}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </Card>

          <DisclaimerBox text={result.disclaimer || "Graph structure describes relationships — not physical causation. Graph proximity ≠ causality."} />
        </div>
      )}

      {!result && !loading && (
        <EmptyState
          icon={<Share2 className="w-12 h-12" />}
          title="No Graph Explanation Yet"
          message="Build a knowledge graph first (Knowledge Graph Explorer), then paste the analysis ID and a node ID above."
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: History
// ---------------------------------------------------------------------------

function HistoryTab() {
  const [explanations, setExplanations] = useState<XaiExplanation[]>([]);
  const [loading, setLoading] = useState(true);
  const [expanded, setExpanded] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const res = await listExplanations({ limit: 50 });
        if (res.status === "ok" && Array.isArray(res.data)) {
          setExplanations(res.data);
        }
      } catch { /* ignore */ }
      setLoading(false);
    })();
  }, []);

  if (loading) {
    return (
      <div className="flex justify-center py-12">
        <Loader2 className="w-8 h-8 animate-spin text-slate-500" />
      </div>
    );
  }

  if (explanations.length === 0) {
    return (
      <EmptyState
        icon={<History className="w-12 h-12" />}
        title="No Explanations Yet"
        message="Generate explanations from the Image, Sensor, Text, or Graph tabs."
      />
    );
  }

  return (
    <div className="space-y-3">
      {explanations.map((exp) => (
        <Card key={exp.id}>
          <div
            className="flex items-center justify-between cursor-pointer"
            onClick={() => setExpanded(expanded === exp.id ? null : exp.id)}
          >
            <div className="flex items-center gap-3 flex-wrap">
              <span className="text-xs bg-blue-900/40 text-blue-300 px-2 py-0.5 rounded">
                {exp.method || "unknown"}
              </span>
              <span className="text-xs text-slate-400">{exp.model_name}</span>
              <span className="text-xs text-slate-500">{exp.created_at?.slice(0, 19).replace("T", " ")}</span>
            </div>
            {expanded === exp.id ? <ChevronDown className="w-4 h-4 text-slate-500" /> : <ChevronRight className="w-4 h-4 text-slate-500" />}
          </div>
          {expanded === exp.id && (
            <div className="mt-3 pt-3 border-t border-slate-800 space-y-2">
              {exp.source_record_ids.length > 0 && (
                <p className="text-xs text-slate-500">Records: {exp.source_record_ids.join(", ")}</p>
              )}
              {exp.evidence_summary && (
                <p className="text-xs text-slate-500 italic">{String(exp.evidence_summary["description"] || "")}</p>
              )}
              <p className="text-xs text-slate-600 font-mono">{exp.id}</p>
            </div>
          )}
        </Card>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main page
// ---------------------------------------------------------------------------

export default function Explainability() {
  const [activeTab, setActiveTab] = useState("image");
  const [summary, setSummary] = useState<XaiSummary | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const res = await getXaiSummary();
        if (res.status === "ok" && res.data) setSummary(res.data);
      } catch { /* ignore */ }
    })();
  }, []);

  return (
    <div>
      <PageHeader
        title="Explainability (XAI)"
        description="Explain model predictions with Grad-CAM, SHAP, entity highlighting, and GNN subgraph analysis."
      />

      {summary && summary.total_explanations > 0 && (
        <div className="mb-6">
          <XaiOverview summary={summary} />
        </div>
      )}

      {/* Tab bar */}
      <div className="flex gap-1 mb-6 border-b border-slate-800">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors -mb-px ${
                activeTab === tab.id
                  ? "border-blue-500 text-blue-400"
                  : "border-transparent text-slate-500 hover:text-slate-300"
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === "image" && <ImageTab />}
      {activeTab === "sensor" && <SensorTab />}
      {activeTab === "text" && <TextTab />}
      {activeTab === "graph" && <GraphTab />}
      {activeTab === "history" && <HistoryTab />}
    </div>
  );
}
