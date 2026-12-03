import { useEffect, useState } from "react";
import { Network, Loader2, AlertTriangle, X } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { CytoscapeGraph } from "./CytoscapeGraph";
import { getStub } from "@/services/api";
import type { GraphData } from "@/types";

interface Props {
  modelId: string;
  modelName?: string;
  onClose: () => void;
}

export function ArchitectureGraph({ modelId, modelName, onClose }: Props) {
  const [architecture, setArchitecture] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<any>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    setSelected(null);
    const id = modelId || modelName || "";
    if (!id) {
      setArchitecture(null);
      setError("No model configured. Select or configure a model to view its architecture.");
      setLoading(false);
      return;
    }
    getStub(`/models/${encodeURIComponent(id)}/architecture`)
      .then((res: any) => { if (active) setArchitecture(res?.data ?? null); })
      .catch((e: any) => { if (active) setError(e?.error?.message || e?.message || "Architecture unavailable"); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [modelId, modelName]);

  const graphData: GraphData | null = architecture ? (() => {
    const nodes = (architecture.layers || []).map((layer: any, i: number) => ({
      data: {
        id: layer.name || `layer-${i}`,
        label: `${i + 1}. ${layer.name || layer.type}\n${layer.type}`,
        type: /conv|cnn|patch/i.test(layer.type || "") ? "image_anomaly"
          : /attention|gat/i.test(layer.type || "") ? "root_cause_candidate"
          : /dropout|pool/i.test(layer.type || "") ? "sensor_anomaly"
          : /linear|dense|embedding|fc/i.test(layer.type || "") ? "fusion_result"
          : /input/i.test(layer.type || "") ? "machine"
          : /output|score|rank/i.test(layer.type || "") ? "defect"
          : "component",
        score: layer.parameter_count ?? null,
        evidence: layer.activation || undefined,
        verification_status: "verified",
      },
    }));
    const edges = (architecture.connections || []).map((connection: any, i: number) => ({
      data: {
        id: `architecture-edge-${i}`,
        source: connection.source,
        target: connection.target,
        type: "data_flow",
        verification_status: "verified",
        evidence: "Configured model connection",
      },
    }));
    return { nodes, edges };
  })() : null;

  return (
    <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4" role="dialog">
      <div className="w-[95vw] max-w-6xl h-[80vh] bg-slate-950 border border-slate-700 rounded-xl shadow-2xl flex flex-col">
        <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Network className="w-4 h-4 text-blue-400" /> Neural Network Architecture Visualization
            </h2>
            {architecture && <p className="text-xs text-slate-500 mt-1">{architecture.model_name} · {architecture.framework} · {architecture.status}</p>}
          </div>
          <button onClick={onClose} className="p-2 text-slate-400 hover:text-white" aria-label="Close"><X className="w-4 h-4" /></button>
        </div>

        {loading ? (
          <div className="flex-1 flex items-center justify-center text-slate-400"><Loader2 className="w-6 h-6 animate-spin mr-2" />Loading architecture...</div>
        ) : error ? (
          <div className="flex-1 flex items-center justify-center p-8">
            <Card className="max-w-lg border-amber-800"><p className="text-sm text-amber-300 flex items-start gap-2"><AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />{error}</p></Card>
          </div>
        ) : graphData ? (
          <div className="flex-1 flex min-h-0">
            <div className="flex-1 min-w-0">
              <CytoscapeGraph data={graphData} layout="breadthfirst" onNodeSelect={(node) => setSelected(node)} />
            </div>
            <aside className="w-72 border-l border-slate-800 p-4 overflow-y-auto">
              <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wide mb-3">Layer Details</h3>
              {selected ? (
                <div className="space-y-3 text-xs">
                  <p><span className="text-slate-500">Layer:</span> <span className="text-slate-200">{selected.label?.replace(/\n/g, " — ")}</span></p>
                  <p><span className="text-slate-500">Type:</span> <span className="text-slate-200">{selected.type}</span></p>
                  <p><span className="text-slate-500">Parameters:</span> <span className="text-slate-200">{selected.score ?? "Not reported"}</span></p>
                  {selected.evidence && <p><span className="text-slate-500">Activation:</span> <span className="text-slate-200">{selected.evidence}</span></p>}
                </div>
              ) : (
                <p className="text-xs text-slate-500">Select a layer to view details.</p>
              )}
              <div className="mt-5 pt-4 border-t border-slate-800 text-xs space-y-2">
                <p className="text-slate-400">Input: <span className="text-slate-200">{architecture.input?.shape || "Not available"}</span></p>
                <p className="text-slate-400">Output: <span className="text-slate-200">{architecture.output?.shape || "Not available"}</span></p>
                <p className="text-slate-400">Parameters: <span className="text-slate-200">{architecture.parameter_count?.toLocaleString?.() ?? "Not reported"}</span></p>
                <p className="text-slate-500 leading-relaxed">{architecture.disclaimer}</p>
              </div>
            </aside>
          </div>
        ) : null}
      </div>
    </div>
  );
}
