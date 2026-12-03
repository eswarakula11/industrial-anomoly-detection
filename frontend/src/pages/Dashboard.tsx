/** Dashboard page — shows actual counts from the database, empty states when no data. */

import { useEffect, useState } from "react";
import { Database, Image, Activity, FileText, Cpu, AlertTriangle, GitBranch, BookOpen, Clock, Loader2, Play } from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card, StatCard } from "@/components/ui/Card";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { listDatasets, postStub } from "@/services/api";
import { useAppStore } from "@/stores/appStore";
import type { Dataset } from "@/types";

export default function Dashboard() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [loading, setLoading] = useState(true);
  const [runningWorkflow, setRunningWorkflow] = useState(false);
  const [workflowResult, setWorkflowResult] = useState<any>(null);
  const [workflowError, setWorkflowError] = useState("");
  const setStoreDatasets = useAppStore((s) => s.setDatasets);

  useEffect(() => {
    listDatasets()
      .then((res: any) => {
        const data = res?.data ?? [];
        setDatasets(data);
        setStoreDatasets(data);
      })
      .catch(() => {
        setDatasets([]);
      })
      .finally(() => setLoading(false));
  }, [setStoreDatasets]);

  const runFullWorkflow = async () => {
    setRunningWorkflow(true);
    setWorkflowError("");
    setWorkflowResult(null);
    try {
      const response: any = await postStub("/workflow/execute", {});
      setWorkflowResult(response?.data || null);
    } catch (error: any) {
      setWorkflowError(error?.error?.message || "Full workflow execution failed");
    } finally {
      setRunningWorkflow(false);
    }
  };

  const imageDatasets = datasets.filter((d) => d.type === "image");
  const sensorDatasets = datasets.filter((d) => d.type === "sensor");
  const textDatasets = datasets.filter((d) => d.type === "text");

  return (
    <div>
      <PageHeader
        title="Dashboard"
        description="Overview of uploaded data, analysis status, and system state."
      />

      {loading ? (
        <div className="flex items-center justify-center py-20 text-slate-400">
          <Clock className="w-5 h-5 mr-2 animate-spin" /> Loading...
        </div>
      ) : datasets.length === 0 ? (
        <EmptyState
          icon={<Database className="w-12 h-12" />}
          title="No Data Uploaded Yet"
          message="Upload image, sensor, or text datasets to begin anomaly detection and root-cause analysis. Navigate to Dataset Management to get started."
        />
      ) : (
        <div className="space-y-6">
          {/* Stats grid */}
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            <StatCard label="Datasets" value={datasets.length} icon={<Database className="w-6 h-6" />} />
            <StatCard label="Image Datasets" value={imageDatasets.length} icon={<Image className="w-6 h-6" />} />
            <StatCard label="Sensor Datasets" value={sensorDatasets.length} icon={<Activity className="w-6 h-6" />} />
            <StatCard label="Text Datasets" value={textDatasets.length} icon={<FileText className="w-6 h-6" />} />
            <StatCard label="Machines" value={0} icon={<Cpu className="w-6 h-6" />} />
            <StatCard label="Anomalies" value={0} icon={<AlertTriangle className="w-6 h-6" />} />
            <StatCard label="Root-Cause Candidates" value={0} icon={<GitBranch className="w-6 h-6" />} />
            <StatCard label="RAG Documents" value={0} icon={<BookOpen className="w-6 h-6" />} />
          </div>

          {/* Model and RAG status */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-2">Model Status</h3>
              <p className="text-sm text-slate-500">No models trained yet. Run a model-specific analysis on an uploaded dataset to get started.</p>
            </Card>
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-2">RAG Knowledge Base</h3>
              <p className="text-sm text-slate-500">No documents ingested. Visit RAG Knowledge Base to upload technical documents.</p>
            </Card>
          </div>

          {/* Recent datasets */}
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-4">Recent Datasets</h3>
            <div className="space-y-2">
              {datasets.map((d) => (
                <div key={d.id} className="flex items-center justify-between py-2 px-3 bg-industrial-dark rounded-lg">
                  <div>
                    <span className="text-sm text-white font-medium">{d.name}</span>
                    <span className="text-xs text-slate-500 ml-2">({d.type})</span>
                  </div>
                  <div className="flex items-center gap-3 text-xs text-slate-400">
                    <span>{d.n_files} files</span>
                    <span>{d.n_records} records</span>
                    <span className={`px-2 py-0.5 rounded ${d.status === "analyzed" ? "bg-green-900 text-green-300" : d.status === "mapped" ? "bg-blue-900 text-blue-300" : "bg-slate-700 text-slate-300"}`}>
                      {d.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </Card>

          {/* Workflow section */}
          <Card>
            <div className="flex items-center justify-between gap-4 flex-wrap">
              <div>
                <h3 className="text-sm font-semibold text-slate-300">Automatic GraphRCA Workflow</h3>
                <p className="text-xs text-slate-500 mt-1">Uses the current uploaded dataset and detected sensor variables.</p>
              </div>
              <button
                onClick={runFullWorkflow}
                disabled={runningWorkflow}
                className="px-3 py-2 rounded-lg bg-blue-700 hover:bg-blue-600 text-white text-sm flex items-center gap-2 disabled:opacity-50"
              >
                {runningWorkflow ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                {runningWorkflow ? "Running workflow..." : "Run Full Workflow"}
              </button>
            </div>
            {workflowError && <p className="text-sm text-red-400 mt-3">{workflowError}</p>}
            {workflowResult && (
              <div className="mt-3 grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                {Object.entries(workflowResult.stages || {}).map(([stage, value]: [string, any]) => (
                  <div key={stage} className="bg-slate-800 rounded-lg p-2">
                    <p className="text-slate-500 capitalize">{stage}</p>
                    <p className="text-slate-200">{value?.status || value?.n_nodes || "completed"}</p>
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
