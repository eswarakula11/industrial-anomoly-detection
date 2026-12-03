/**
 * Experiment Comparison — Phase 12
 *
 * Side-by-side comparison of evaluation experiments.
 * Only valid between experiments with the same experiment_type, dataset, and target.
 */

import { useState, useEffect } from "react";
import { GitCompare, Plus, Trash2, Loader2, AlertTriangle, Info } from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, Cell } from "recharts";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { listEvaluationRuns, compareEvaluations } from "@/services/api";
import type { EvaluationRun } from "@/types";

const NUMERIC_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                          "mrr", "map", "hits_at_1", "hits_at_3", "hits_at_5"];

export default function ExperimentComparison() {
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [comparing, setComparing] = useState(false);
  const [comparison, setComparison] = useState<{
    experiments: EvaluationRun[];
    comparison_summary: { best_model_by_f1?: string; best_f1?: number; f1_range?: number[]; disclaimer?: string } | null;
  } | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    listEvaluationRuns({ status: "completed", limit: 50 }).then((res) => {
      if (res.status === "ok" && Array.isArray(res.data)) setRuns(res.data);
      setLoading(false);
    });
  }, []);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleCompare = async () => {
    if (selectedIds.length < 2) return;
    setComparing(true);
    setError("");
    setComparison(null);
    try {
      const res = await compareEvaluations(selectedIds);
      if (res.status === "ok" && res.data) setComparison(res.data as typeof comparison);
      else setError("Comparison failed");
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Comparison failed");
    } finally {
      setComparing(false);
    }
  };

  // Build chart data for comparable metrics
  const buildChartData = () => {
    if (!comparison?.experiments) return [];
    const metrics = NUMERIC_METRICS.filter((m) =>
      comparison.experiments.some((e) => e.metrics && typeof e.metrics[m] === "number")
    );
    return metrics.map((metric) => {
      const row: Record<string, string | number> = { metric };
      comparison.experiments.forEach((e) => {
        const v = e.metrics?.[metric];
        if (typeof v === "number") row[e.model_name || e.id.slice(0, 8)] = v;
      });
      return row;
    });
  };

  const chartData = buildChartData();
  const modelNames = comparison?.experiments.map((e) => e.model_name || e.id.slice(0, 8)) || [];
  const COLORS = ["#3b82f6", "#22c55e", "#f59e0b", "#ef4444", "#a855f7"];

  if (loading) {
    return (
      <div>
        <PageHeader title="Experiment Comparison" description="Compare experiments side-by-side." />
        <div className="flex justify-center py-12"><Loader2 className="w-8 h-8 animate-spin text-slate-500" /></div>
      </div>
    );
  }

  return (
    <div>
      <PageHeader
        title="Experiment Comparison"
        description="Compare completed evaluation experiments side-by-side. Only valid between compatible experiments."
      />

      <div className="space-y-5">
        {/* Warning */}
        <div className="flex items-start gap-2 bg-amber-950/40 border border-amber-800/50 rounded-lg px-3 py-2 text-xs text-amber-300">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>
            Comparison is only valid between experiments with the same experiment_type, dataset, and evaluation target.
            Comparing incompatible experiments may produce misleading results.
          </span>
        </div>

        {/* Selection */}
        <Card>
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-300">Select Experiments to Compare</h3>
            <Button onClick={handleCompare} disabled={selectedIds.length < 2 || comparing}>
              {comparing
                ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Comparing...</>
                : <><GitCompare className="w-4 h-4 inline mr-1" /> Compare ({selectedIds.length})</>
              }
            </Button>
          </div>

          {runs.length === 0 ? (
            <p className="text-sm text-slate-500">No completed evaluation runs are available to compare.</p>
          ) : (
            <div className="space-y-1 max-h-64 overflow-y-auto">
              {runs.map((run) => (
                <label key={run.id} className="flex items-center gap-3 cursor-pointer hover:bg-slate-800/50 rounded px-2 py-1">
                  <input
                    type="checkbox"
                    checked={selectedIds.includes(run.id)}
                    onChange={() => toggleSelect(run.id)}
                    className="rounded"
                  />
                  <span className="text-xs text-slate-400">{run.experiment_type}</span>
                  <span className="text-sm text-slate-200">{run.model_name}</span>
                  {run.metrics?.f1 !== undefined && (
                    <span className="text-xs text-blue-400 ml-auto">F1={run.metrics.f1}</span>
                  )}
                </label>
              ))}
            </div>
          )}
        </Card>

        {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

        {/* Comparison results */}
        {comparison && (
          <div className="space-y-4">
            {/* Summary */}
            {comparison.comparison_summary && (
              <Card>
                <h3 className="text-sm font-semibold text-slate-300 mb-2">Comparison Summary</h3>
                <div className="flex flex-wrap gap-4 text-sm">
                  {comparison.comparison_summary.best_model_by_f1 && (
                    <div>
                      <p className="text-xs text-slate-500">Best by F1</p>
                      <p className="text-slate-200 font-medium">{comparison.comparison_summary.best_model_by_f1}</p>
                    </div>
                  )}
                  {comparison.comparison_summary.best_f1 !== undefined && (
                    <div>
                      <p className="text-xs text-slate-500">Best F1</p>
                      <p className="text-slate-200 font-mono">{comparison.comparison_summary.best_f1.toFixed(4)}</p>
                    </div>
                  )}
                </div>
                {comparison.comparison_summary.disclaimer && (
                  <p className="text-xs text-slate-600 italic mt-2">{comparison.comparison_summary.disclaimer}</p>
                )}
              </Card>
            )}

            {/* Metric chart */}
            {chartData.length > 0 && (
              <Card>
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Metric Comparison</h3>
                <ResponsiveContainer width="100%" height={Math.max(200, chartData.length * 50)}>
                  <BarChart data={chartData} layout="vertical" margin={{ left: 100 }}>
                    <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                    <YAxis type="category" dataKey="metric" tick={{ fontSize: 10 }} width={110} />
                    <Tooltip formatter={(v: number) => v.toFixed(4)} />
                    <Legend />
                    {modelNames.map((name, i) => (
                      <Bar key={name} dataKey={name} fill={COLORS[i % COLORS.length]} radius={[0, 3, 3, 0]} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </Card>
            )}

            {/* Detailed table */}
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">Detailed Metrics</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-700">
                      <th className="text-left text-slate-400 py-1 pr-3">Metric</th>
                      {comparison.experiments.map((e) => (
                        <th key={e.id} className="text-right text-slate-400 py-1 px-2">
                          {e.model_name || e.id.slice(0, 8)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {NUMERIC_METRICS.map((m) => {
                      const vals = comparison.experiments.map((e) => e.metrics?.[m]);
                      if (vals.every((v) => v === undefined)) return null;
                      return (
                        <tr key={m} className="border-b border-slate-800/50">
                          <td className="text-slate-400 py-1 pr-3 font-mono">{m}</td>
                          {vals.map((v, i) => (
                            <td key={i} className="text-right text-slate-200 py-1 px-2 font-mono">
                              {typeof v === "number" ? v.toFixed(4) : "—"}
                            </td>
                          ))}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
        )}

        {!comparison && !comparing && runs.length === 0 && (
          <EmptyState
            icon={<GitCompare className="w-12 h-12" />}
            title="No Completed Experiments"
            message="Completed evaluation runs will appear here when available."
          />
        )}
      </div>
    </div>
  );
}
