import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  Download,
  Loader2,
  Play,
  Search,
} from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card, StatCard } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { CytoscapeGraph } from "@/components/graph/CytoscapeGraph";
import {
  explainUploadedAnomaly,
  getDatasetPreview,
  listDatasets,
  runDatasetAnomalyDetection,
} from "@/services/api";
import type {
  AnomalyDetectionOptions,
  Dataset,
  DatasetPreview,
  TabularAnomalyRecord,
  TabularAnomalyResult,
} from "@/types";

function displayValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function downloadAnomalies(records: TabularAnomalyRecord[]) {
  const columns = Array.from(new Set([
    "row_id", "score", "prediction", "detection_methods", "reason",
    ...records.flatMap((record) => Object.keys(record.row)),
  ]));
  const quote = (value: unknown) => `"${displayValue(value).replace(/"/g, '""')}"`;
  const csv = [
    columns.map(quote).join(","),
    ...records.map((record) => columns.map((column) => {
      if (column === "detection_methods") return quote(record.detection_methods.join("; "));
      if (column === "row_id" || column === "score" || column === "prediction" || column === "reason") {
        return quote(record[column as keyof TabularAnomalyRecord]);
      }
      return quote(record.row[column]);
    }).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "detected_anomalies.csv";
  anchor.click();
  URL.revokeObjectURL(url);
}

export default function AnomalyDetection() {
  const [options, setOptions] = useState<AnomalyDetectionOptions>({
    methods: ["limits", "zscore", "iqr", "multivariate", "graph"],
    limits: {},
    score_threshold: 0.5,
    z_score_threshold: 2,
    iqr_multiplier: 1.5,
    multivariate_threshold: 2.5,
    graph_deviation_threshold: 2,
    n_neighbors: 5,
  });
  const [limitInputs, setLimitInputs] = useState<Record<string, { min: string; max: string }>>({});
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const [result, setResult] = useState<TabularAnomalyResult | null>(null);
  const [loadingDatasets, setLoadingDatasets] = useState(true);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [detecting, setDetecting] = useState(false);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [selectedRecord, setSelectedRecord] = useState<TabularAnomalyRecord | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [explanation, setExplanation] = useState("");

  useEffect(() => {
    listDatasets()
      .then((response) => {
        const available = response.data ?? [];
        setDatasets(available);
        if (available.length) setDatasetId(available[0].id);
      })
      .catch((reason: any) => setError(reason?.error?.message || "Unable to load datasets."))
      .finally(() => setLoadingDatasets(false));
  }, []);

  useEffect(() => {
    if (!datasetId) {
      setPreview(null);
      setResult(null);
      return;
    }
    let active = true;
    setLoadingPreview(true);
    setError("");
    setResult(null);
    setSelectedRecord(null);
    setExplanation("");
    setLimitInputs({});
    getDatasetPreview(datasetId)
      .then((response) => { if (active) setPreview(response.data); })
      .catch((reason: any) => {
        if (active) {
          setPreview(null);
          setError(reason?.error?.message || "Unable to preview this dataset. Select a dataset containing CSV files.");
        }
      })
      .finally(() => { if (active) setLoadingPreview(false); });
    return () => { active = false; };
  }, [datasetId]);

  const anomalies = useMemo(
    () => result?.records.filter((record) => record.prediction === "POTENTIAL ANOMALY") ?? [],
    [result],
  );
  const filteredAnomalies = useMemo(() => {
    const query = filter.trim().toLowerCase();
    if (!query) return anomalies;
    return anomalies.filter((record) =>
      `${record.row_id} ${record.score} ${record.reason} ${JSON.stringify(record.row)}`.toLowerCase().includes(query),
    );
  }, [anomalies, filter]);

  const runDetection = async () => {
    if (!datasetId) return;
    setDetecting(true);
    setError("");
    setExplanation("");
    setSelectedRecord(null);
    try {
      const currentOptions = {
        ...options,
        limits: Object.fromEntries(Object.entries(limitInputs).flatMap(([column, bounds]) => {
          const parsed = {
            ...(bounds.min.trim() ? { min: Number(bounds.min) } : {}),
            ...(bounds.max.trim() ? { max: Number(bounds.max) } : {}),
          };
          return Object.keys(parsed).length ? [[column, parsed]] : [];
        })),
      };
      setOptions(currentOptions);
      const response = await runDatasetAnomalyDetection(datasetId, currentOptions);
      setResult(response.data);
    } catch (reason: any) {
      setError(reason?.error?.message || "Anomaly detection failed. Check the CSV and try again.");
    } finally {
      setDetecting(false);
    }
  };

  const selectRecord = (record: TabularAnomalyRecord | null) => {
    setSelectedRecord(record);
    setExplanation("");
  };

  const explainSelected = async () => {
    if (!datasetId || !selectedRecord) return;
    setExplaining(true);
    setExplanation("");
    try {
      const response = await explainUploadedAnomaly({
        dataset_id: datasetId,
        row_id: selectedRecord.row_id,
        options: result?.options ?? options,
      });
      setExplanation(
        response.data?.generated_text
          || response.data?.message
          || "The explanation service returned no response.",
      );
    } catch (reason: any) {
      setExplanation(reason?.error?.message || "Unable to generate an explanation.");
    } finally {
      setExplaining(false);
    }
  };

  const toggleMethod = (method: string) => {
    setOptions((current) => ({
      ...current,
      methods: current.methods.includes(method)
        ? current.methods.filter((item) => item !== method)
        : [...current.methods, method],
    }));
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Industrial Anomaly Detection"
        description="Analyze uploaded CSV records, detect unusual behavior, and explore record similarity."
      />

      <Card>
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end">
          <div className="flex-1">
            <label htmlFor="anomaly-dataset" className="mb-1 block text-xs text-slate-400">Uploaded CSV dataset</label>
            <select
              id="anomaly-dataset"
              value={datasetId}
              onChange={(event) => setDatasetId(event.target.value)}
              disabled={loadingDatasets || datasets.length === 0}
              className="w-full rounded-lg border border-industrial-border bg-industrial-dark px-3 py-2 text-sm text-slate-200"
            >
              <option value="">{loadingDatasets ? "Loading datasets..." : "Select dataset"}</option>
              {datasets.map((dataset) => (
                <option key={dataset.id} value={dataset.id}>{dataset.name} · {dataset.n_records} records</option>
              ))}
            </select>
            <p className="mt-1 text-xs text-slate-500">
              Need a new dataset? <Link to="/datasets" className="text-blue-400 hover:underline">Upload it in Dataset Management</Link>.
            </p>
          </div>
          <div className="w-full lg:w-64">
            <label htmlFor="anomaly-threshold" className="mb-1 flex justify-between text-xs text-slate-400">
              <span>Potential anomaly score cutoff</span><span>{options.score_threshold.toFixed(2)}</span>
            </label>
            <input
              id="anomaly-threshold"
              type="range"
              min="0"
              max="1.00"
              step="0.01"
              value={options.score_threshold}
              onChange={(event) => setOptions((current) => ({ ...current, score_threshold: Number(event.target.value) }))}
              className="w-full accent-blue-500"
            />
          </div>
          <Button onClick={runDetection} disabled={!datasetId || detecting || loadingPreview || !preview}>
            {detecting ? <><Loader2 className="mr-2 inline h-4 w-4 animate-spin" />Analyzing...</> : <><Play className="mr-2 inline h-4 w-4" />Run detection</>}
          </Button>
        </div>
        <div className="mt-4 border-t border-industrial-border pt-3">
          <button
            type="button"
            className="text-sm text-blue-400 hover:underline"
            onClick={() => setShowSettings((value) => !value)}
            aria-expanded={showSettings}
          >
            {showSettings ? "Hide detection settings" : "Configure detection methods and operating limits"}
          </button>
          {showSettings && (
            <div className="mt-4 space-y-4">
              <div>
                <p className="mb-2 text-xs font-medium text-slate-300">Detection methods</p>
                <div className="flex flex-wrap gap-3">
                  {[
                    ["limits", "Operating limits"],
                    ["zscore", "Z-score"],
                    ["iqr", "IQR outliers"],
                    ["multivariate", "Multivariate deviation"],
                    ["graph", "Graph-neighbor deviation"],
                  ].map(([method, label]) => (
                    <label key={method} className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={options.methods.includes(method)}
                        onChange={() => toggleMethod(method)}
                        className="accent-blue-500"
                      />
                      {label}
                    </label>
                  ))}
                </div>
              </div>
              <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                {([
                  ["z_score_threshold", "Z-score cutoff", 0.1],
                  ["iqr_multiplier", "IQR multiplier", 0.1],
                  ["multivariate_threshold", "Multivariate sensitivity", 0.1],
                  ["graph_deviation_threshold", "Graph deviation sensitivity", 0.1],
                  ["n_neighbors", "Graph neighbors (K)", 1],
                ] as const).map(([key, label, step]) => (
                  <label key={key} className="text-xs text-slate-400">
                    {label}
                    <input
                      type="number"
                      min={step}
                      max={key === "n_neighbors" ? 50 : undefined}
                      step={step}
                      value={options[key]}
                      onChange={(event) => setOptions((current) => ({ ...current, [key]: Number(event.target.value) }))}
                      className="mt-1 w-full rounded border border-industrial-border bg-industrial-dark px-2 py-1.5 text-slate-200"
                    />
                  </label>
                ))}
              </div>
              {(preview?.sensor_features ?? []).length > 0 && (
                <div>
                  <p className="mb-2 text-xs font-medium text-slate-300">Optional machine operating limits</p>
                  <p className="mb-2 text-xs text-slate-500">Enter a minimum and/or maximum for a sensor. Blank values are ignored.</p>
                  <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
                    {(preview?.sensor_features ?? []).map((column) => (
                      <div key={column} className="grid grid-cols-[minmax(0,1fr)_5rem_5rem] items-center gap-2">
                        <span className="truncate text-xs text-slate-300" title={column}>{column}</span>
                        <input
                          type="number"
                          aria-label={`${column} minimum limit`}
                          placeholder="Min"
                          value={limitInputs[column]?.min ?? ""}
                          onChange={(event) => setLimitInputs((current) => ({
                            ...current,
                            [column]: { min: event.target.value, max: current[column]?.max ?? "" },
                          }))}
                          className="w-full rounded border border-industrial-border bg-industrial-dark px-2 py-1 text-xs text-slate-200"
                        />
                        <input
                          type="number"
                          aria-label={`${column} maximum limit`}
                          placeholder="Max"
                          value={limitInputs[column]?.max ?? ""}
                          onChange={(event) => setLimitInputs((current) => ({
                            ...current,
                            [column]: { min: current[column]?.min ?? "", max: event.target.value },
                          }))}
                          className="w-full rounded border border-industrial-border bg-industrial-dark px-2 py-1 text-xs text-slate-200"
                        />
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
        {error && <p role="alert" className="mt-3 text-sm text-red-400">{error}</p>}
      </Card>

      {loadingPreview && <div className="py-5 text-center text-sm text-slate-400">Loading dataset preview...</div>}

      {preview && (
        <Card>
          <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="font-semibold text-white">Dataset preview</h2>
              <p className="text-xs text-slate-500">{preview.rows} rows · {preview.columns} columns · {preview.missing_values} missing values</p>
            </div>
            <div className="text-xs text-slate-400">
              <span className="text-slate-300">Numeric sensors:</span> {preview.sensor_features.join(", ") || "none"}
              <br />
              <span className="text-slate-300">Categorical:</span> {preview.categorical_features.join(", ") || "none"}
              {preview.datetime_features?.length > 0 && <><br /><span className="text-slate-300">Date/time:</span> {preview.datetime_features.join(", ")}</>}
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-max text-left text-xs">
              <thead><tr className="border-b border-industrial-border text-slate-400">
                {preview.column_names.map((column) => <th key={column} className="px-2 py-2">{column}<span className="ml-1 text-slate-600">({preview.missing_by_column[column] ?? 0} missing)</span></th>)}
              </tr></thead>
              <tbody>
                {preview.preview.map((row, index) => (
                  <tr key={index} className="border-b border-industrial-border/50 text-slate-300">
                    {preview.column_names.map((column) => <td key={column} className="px-2 py-2">{displayValue(row[column])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {result && (
        <>
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard label="Total records analyzed" value={result.summary.total_records} />
            <StatCard label="Normal records" value={result.summary.normal_records} icon={<CheckCircle2 className="h-6 w-6 text-green-500" />} />
            <StatCard label="Detected anomalies" value={result.summary.anomalies} icon={<AlertTriangle className="h-6 w-6 text-red-500" />} />
            <StatCard label="Anomaly percentage" value={`${result.summary.anomaly_percentage}%`} />
          </section>

          <Card>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-semibold text-white">Detection status: <span className="text-green-400">{result.detection_status}</span></h2>
                <p className="mt-1 text-xs text-slate-400">Detection: {result.detection_name} · Score cutoff: {result.threshold.toFixed(2)}</p>
                <p className="mt-1 text-xs text-slate-500">Methods: {result.selected_methods.map((method) => result.method_names[method]).join(", ")} · Graph: {result.graph_method}</p>
                {result.method_status.limits && <p className="mt-1 text-xs text-slate-500">{result.method_status.limits}</p>}
              </div>
              <div className="flex gap-2">
                <span className="rounded bg-green-500/15 px-2 py-1 text-xs text-green-400">Normal</span>
                <span className="rounded bg-red-500/15 px-2 py-1 text-xs text-red-400">Potential anomaly</span>
              </div>
            </div>
          </Card>

          <Card>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-semibold text-white">Record similarity graph</h2>
                <p className="text-xs text-slate-500">Each node is an uploaded row; edges connect nearest feature-space neighbors. Drag, zoom, and select a node.</p>
              </div>
              <span className="text-xs text-slate-400">{result.graph.nodes.length} nodes · {result.graph.edges.length} similarity edges</span>
            </div>
            <div className="h-[520px]">
              <CytoscapeGraph
                data={result.graph}
                layout={result.graph.nodes.length > 500 ? "grid" : "cose-bilkent"}
                onNodeSelect={(node) => selectRecord(
                  node ? result.records.find((record) => record.row_id === node.row_id) ?? null : null,
                )}
                highlightedNodeIds={selectedRecord ? new Set([`record-${selectedRecord.row_id}`]) : new Set()}
              />
            </div>
          </Card>

          <Card>
            <div className="mb-3 flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
              <div>
                <h2 className="font-semibold text-white">Potential anomaly records</h2>
                <p className="text-xs text-slate-500">Original uploaded values and feature deviations; row IDs are zero-based CSV record positions.</p>
              </div>
              <div className="flex gap-2">
                <label className="relative">
                  <Search className="absolute left-2 top-2 h-4 w-4 text-slate-500" />
                  <input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Filter anomalies" className="w-48 rounded border border-industrial-border bg-industrial-dark py-1.5 pl-8 pr-2 text-sm text-slate-200" />
                </label>
                <Button variant="secondary" size="sm" onClick={() => downloadAnomalies(anomalies)} disabled={!anomalies.length}>
                  <Download className="mr-1 inline h-4 w-4" />CSV
                </Button>
              </div>
            </div>
            {filteredAnomalies.length ? (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[900px] text-left text-sm">
                  <thead><tr className="border-b border-industrial-border text-xs text-slate-400">
                    <th className="px-2 py-2">Original row ID</th><th className="px-2 py-2">Score</th><th className="px-2 py-2">Prediction</th><th className="px-2 py-2">Method</th><th className="px-2 py-2">Sensor values</th><th className="px-2 py-2">Reason</th><th className="px-2 py-2">Details</th>
                  </tr></thead>
                  <tbody>
                    {filteredAnomalies.map((record) => (
                      <tr key={record.row_id} className={`border-b border-industrial-border/50 text-slate-300 ${selectedRecord?.row_id === record.row_id ? "bg-industrial-accent/10" : ""}`}>
                        <td className="px-2 py-2 font-mono">{record.row_id}</td>
                        <td className="px-2 py-2">{record.score.toFixed(4)}</td>
                        <td className="px-2 py-2 text-red-400">{record.prediction}</td>
                        <td className="px-2 py-2 text-xs">{record.detection_methods.map((method) => result.method_names[method] ?? method).join(", ") || "Score cutoff"}</td>
                        <td className="max-w-[24rem] px-2 py-2 text-xs">{record.important_features.map((feature) => `${feature.feature}: ${displayValue(feature.value)}`).join(", ") || "—"}</td>
                        <td className="max-w-[32rem] px-2 py-2 text-xs">{record.reason}</td>
                        <td className="px-2 py-2"><button onClick={() => selectRecord(record)} className="text-blue-400 hover:underline">Select</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <p className="py-6 text-center text-sm text-slate-500">{anomalies.length ? "No anomalies match this filter." : "No records exceed the selected anomaly threshold."}</p>}
          </Card>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card>
              <h2 className="mb-3 font-semibold text-white">Selected record details</h2>
              {selectedRecord ? (
                <>
                  <p className={`mb-2 text-sm ${selectedRecord.prediction === "POTENTIAL ANOMALY" ? "text-red-400" : "text-green-400"}`}>Row {selectedRecord.row_id} · {selectedRecord.prediction} · score {selectedRecord.score.toFixed(4)}</p>
                  <p className="mb-2 text-xs text-slate-400">Methods: {selectedRecord.detection_methods.map((method) => result.method_names[method] ?? method).join(", ") || "Combined score cutoff"} · {selectedRecord.reason}</p>
                  <div className="max-h-72 overflow-auto">
                    <table className="w-full text-left text-xs">
                      <tbody>{Object.entries(selectedRecord.row).map(([key, value]) => (
                        <tr key={key} className="border-b border-industrial-border/50"><th className="py-1 pr-3 text-slate-400">{key}</th><td className="py-1 text-slate-200">{displayValue(value)}</td></tr>
                      ))}</tbody>
                    </table>
                  </div>
                  <div className="mt-3 space-y-1">
                    {selectedRecord.important_features.map((feature) => (
                      <p key={feature.feature} className="text-xs text-amber-300">{feature.feature}: {displayValue(feature.value)} (typical {displayValue(feature.baseline)})</p>
                    ))}
                  </div>
                  <Button className="mt-4" onClick={explainSelected} disabled={explaining || selectedRecord.prediction !== "POTENTIAL ANOMALY"}>
                    {explaining ? <><Loader2 className="mr-2 inline h-4 w-4 animate-spin" />Explaining...</> : <><Brain className="mr-2 inline h-4 w-4" />Explain with LLM</>}
                  </Button>
                    {selectedRecord.prediction === "NORMAL" && <p className="mt-2 text-xs text-slate-500">LLM explanations are available for potential anomalies.</p>}
                  {explanation && <p className="mt-3 whitespace-pre-wrap rounded bg-industrial-dark p-3 text-sm text-slate-300">{explanation}</p>}
                </>
              ) : <p className="py-6 text-sm text-slate-500">Select a red graph node or potential-anomaly row to inspect its original values and request an explanation.</p>}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
