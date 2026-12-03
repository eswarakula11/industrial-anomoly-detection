/**
 * Reports — Phase 12
 *
 * Generate and download PDF, CSV, JSON, and Excel reports from actual persisted data.
 * Reports include experiment provenance and are explicitly labelled as system-generated.
 */

import { useState, useEffect } from "react";
import {
  FileBarChart, Download, Loader2, AlertTriangle, Info,
  RefreshCw, FileText, Table, FileJson,
} from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { generateReport, listReports } from "@/services/api";
import type { ReportRecord } from "@/types";
import { useWorkflow } from "@/hooks/useWorkflow";

const REPORT_TYPES = [
  { value: "anomaly_summary", label: "Anomaly Detection Summary" },
  { value: "root_cause", label: "Root-Cause Analysis Report" },
  { value: "experiment_summary", label: "Experiment Summary" },
  { value: "evaluation", label: "Evaluation Metrics Report" },
  { value: "full_pipeline", label: "Full Pipeline Report" },
];

const FORMAT_OPTIONS = [
  { value: "pdf", label: "PDF", icon: FileText },
  { value: "csv", label: "CSV", icon: Table },
  { value: "json", label: "JSON", icon: FileJson },
  { value: "xlsx", label: "Excel", icon: Table },
];

function FormatBadge({ format }: { format: string }) {
  const colors: Record<string, string> = {
    pdf: "bg-red-900/50 text-red-300",
    csv: "bg-green-900/50 text-green-300",
    json: "bg-blue-900/50 text-blue-300",
    xlsx: "bg-teal-900/50 text-teal-300",
    txt: "bg-slate-700 text-slate-300",
  };
  return (
    <span className={`text-xs px-2 py-0.5 rounded uppercase font-mono ${colors[format] || "bg-slate-700 text-slate-300"}`}>
      {format}
    </span>
  );
}

export default function Reports() {
  const [reportType, setReportType] = useState("anomaly_summary");
  const [format, setFormat] = useState("pdf");
  const [analysisId, setAnalysisId] = useState("");
  const [generating, setGenerating] = useState(false);
  const [reports, setReports] = useState<ReportRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastGenerated, setLastGenerated] = useState<{ report_id: string; disclaimer: string } | null>(null);

  const loadReports = async () => {
    try {
      const res = await listReports();
      if (res.status === "ok" && Array.isArray(res.data)) setReports(res.data);
    } catch { /* ignore */ }
    setLoading(false);
  };

  useEffect(() => { loadReports(); }, []);

  const handleGenerate = async () => {
    setGenerating(true);
    setError("");
    setLastGenerated(null);
    try {
      const res = await generateReport({
        report_type: reportType,
        analysis_id: analysisId.trim() || undefined,
        format,
      });
      if (res.status === "ok" && res.data) {
        setLastGenerated(res.data);
        await loadReports();
      } else {
        setError("Report generation failed");
      }
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Report generation failed");
    } finally {
      setGenerating(false);
    }
  };

  const handleDownload = (reportId: string) => {
    window.open(`/api/reports/${reportId}/download`, "_blank");
  };

  return (
    <div>
      <PageHeader
        title="Reports"
        description="Generate downloadable reports from actual persisted analysis data."
      />

      <div className="space-y-5">
        {/* Disclaimer */}
        <div className="flex items-start gap-2 bg-blue-950/40 border border-blue-800/40 rounded-lg px-3 py-2 text-xs text-blue-300">
          <Info className="w-4 h-4 shrink-0 mt-0.5" />
          <span>
            Reports are generated from persisted database records only.
            Missing metrics are labelled "N/A" — never fabricated.
            Reports are system-generated and have not been independently peer-reviewed.
          </span>
        </div>

        {/* Generator */}
        <Card>
          <h3 className="text-sm font-semibold text-slate-300 mb-3">Generate Report</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="text-xs text-slate-400 block mb-1">Report Type</label>
              <select
                value={reportType}
                onChange={(e) => setReportType(e.target.value)}
                className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
              >
                {REPORT_TYPES.map((r) => (
                  <option key={r.value} value={r.value}>{r.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">Format</label>
              <div className="flex gap-2">
                {FORMAT_OPTIONS.map((f) => {
                  const Icon = f.icon;
                  return (
                    <button
                      key={f.value}
                      onClick={() => setFormat(f.value)}
                      className={`flex-1 py-2 text-xs rounded-lg border transition-colors ${
                        format === f.value
                          ? "border-blue-500 bg-blue-900/40 text-blue-300"
                          : "border-slate-700 text-slate-500 hover:text-slate-300"
                      }`}
                    >
                      <Icon className="w-3 h-3 mx-auto mb-0.5" />
                      {f.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
          <div className="mt-3">
            <Button onClick={handleGenerate} disabled={generating}>
              {generating
                ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Generating...</>
                : <><FileBarChart className="w-4 h-4 inline mr-1" /> Generate Report</>
              }
            </Button>
          </div>
        </Card>

        {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

        {lastGenerated && (
          <Card>
            <div className="flex items-center gap-2 mb-2">
              <span className="text-xs bg-green-900/50 text-green-300 px-2 py-0.5 rounded">Generated</span>
              <span className="text-xs text-slate-400 font-mono">{lastGenerated.report_id}</span>
            </div>
            <p className="text-xs text-slate-500 italic">{lastGenerated.disclaimer}</p>
            <div className="mt-2">
              <Button variant="secondary" onClick={() => handleDownload(lastGenerated.report_id)}>
                <Download className="w-4 h-4 inline mr-1" /> Download
              </Button>
            </div>
          </Card>
        )}

        {/* Reports list */}
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-300">Generated Reports</h3>
          <button onClick={loadReports} className="text-slate-500 hover:text-slate-300">
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>

        {loading ? (
          <div className="flex justify-center py-8"><Loader2 className="w-6 h-6 animate-spin text-slate-500" /></div>
        ) : reports.length === 0 ? (
          <EmptyState
            icon={<FileBarChart className="w-12 h-12" />}
            title="No Reports Generated"
            message="Use the form above to generate your first report."
          />
        ) : (
          <div className="space-y-2">
            {reports.map((r) => (
              <Card key={r.id}>
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 mb-1">
                      <FormatBadge format={r.format} />
                      <span className="text-sm text-slate-200">{r.report_type.replace(/_/g, " ")}</span>
                      {!r.file_exists && (
                        <span className="text-xs text-red-400 flex items-center gap-1">
                          <AlertTriangle className="w-3 h-3" /> File missing
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-slate-500">
                      {r.created_at?.slice(0, 19).replace("T", " ")}
                      {r.report_metadata?.n_anomalies !== undefined && (
                        <span className="ml-2">{r.report_metadata.n_anomalies as number} anomalies</span>
                      )}
                    </p>
                  </div>
                  {r.file_exists && (
                    <Button variant="secondary" onClick={() => handleDownload(r.id)}>
                      <Download className="w-4 h-4" />
                    </Button>
                  )}
                </div>
              </Card>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
