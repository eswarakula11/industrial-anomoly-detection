/** Machine Sensor Analysis page — Phase 5: EDA, training, inference, experiments, prediction detail, explainability. */

import { useState, useEffect, useCallback } from "react";
import { Activity, Play, Loader2, Beaker, ChevronRight, X, Microscope, History, BarChart3 } from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { postStub, getStub } from "@/services/api";
import { ArchitectureButton } from "@/components/graph/ArchitectureButton";
import { useWorkflow } from "@/hooks/useWorkflow";
import { useAppStore } from "@/stores/appStore";

type Tab = "eda" | "analyze" | "train" | "experiments" | "results";

export default function SensorAnalysis() {
  const { datasetId } = useWorkflow();
  const [tab, setTab] = useState<Tab>("eda");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [selectedDataset, setSelectedDataset] = useState("");
  const [modelName, setModelName] = useState("isolation_forest");
  const [eda, setEda] = useState<any>(null);
  const [loadingEda, setLoadingEda] = useState(false);
  const [running, setRunning] = useState(false);
  const [training, setTraining] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [results, setResults] = useState<any[]>([]);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [error, setError] = useState("");
  const [selectedPrediction, setSelectedPrediction] = useState<any>(null);
  const [predictionDetail, setPredictionDetail] = useState<any>(null);
  const [explanation, setExplanation] = useState<any>(null);
  const [explaining, setExplaining] = useState(false);
  const [trainParams, setTrainParams] = useState({ test_ratio: 0.2 });
  const [trainResult, setTrainResult] = useState<any>(null);

  useEffect(() => {
    if (!selectedDataset && datasetId) setSelectedDataset(datasetId);
  }, [datasetId, selectedDataset]);

  useEffect(() => {
    getStub("/sensor/datasets").then((res: any) => setDatasets(res?.data ?? [])).catch(() => setDatasets([]));
    getStub("/sensor/models").then((res: any) => setModels(res?.data ?? [])).catch(() => setModels([]));
    loadExperiments();
  }, []);

  useEffect(() => {
    const cached = useAppStore.getState().getPageCache("sensor");
    if (cached) {
      if (cached.eda) setEda(cached.eda);
      if (cached.result) setResult(cached.result);
      if (cached.results) setResults(cached.results);
      if (cached.experiments) setExperiments(cached.experiments);
    }
  }, []);

  useEffect(() => {
    useAppStore.getState().setPageCache("sensor", { eda, result, results, experiments });
  }, [eda, result, results, experiments]);

  const loadExperiments = useCallback(async () => {
    try { const res: any = await getStub("/sensor/experiments"); setExperiments(res?.data ?? []); }
    catch { setExperiments([]); }
  }, []);

  const selectedModelInfo = models.find(m => m.name === modelName);

  // --- EDA ---
  const handleLoadEDA = async () => {
    if (!selectedDataset) return;
    setLoadingEda(true); setError("");
    try {
      const res: any = await getStub(`/sensor/datasets/${selectedDataset}/eda`);
      setEda(res?.data);
    } catch (e: any) { setError(e?.error?.message || "EDA failed"); }
    finally { setLoadingEda(false); }
  };

  // --- Analyze ---
  const handleAnalyze = async () => {
    if (!selectedDataset) return;
    setRunning(true); setError(""); setResult(null); setResults([]);
    try {
      const res: any = await postStub("/sensor/analyze", { dataset_id: selectedDataset, model_name: modelName, params: {} });
      setResult(res?.data);
      if (res?.data?.analysis_id) {
        const r: any = await getStub(`/sensor/results/${res.data.analysis_id}?page=1&page_size=50`);
        setResults(r?.data?.results ?? []);
      }
      loadExperiments();
    } catch (e: any) { setError(e?.error?.message || "Analysis failed"); }
    finally { setRunning(false); }
  };

  // --- Train ---
  const handleTrain = async () => {
    if (!selectedDataset) return;
    setTraining(true); setError(""); setTrainResult(null);
    try {
      const res: any = await postStub("/sensor/train", { dataset_id: selectedDataset, model_name: modelName, params: trainParams });
      setTrainResult(res?.data);
      loadExperiments();
    } catch (e: any) { setError(e?.error?.message || "Training failed"); }
    finally { setTraining(false); }
  };

  // --- Prediction detail ---
  const handleSelectPrediction = async (predId: string) => {
    setSelectedPrediction(predId);
    setPredictionDetail(null); setExplanation(null);
    try {
      const res: any = await getStub(`/sensor/prediction/${predId}`);
      setPredictionDetail(res?.data);
    } catch { setPredictionDetail(null); }
  };

  // --- Explain ---
  const handleExplain = async () => {
    if (!selectedPrediction) return;
    setExplaining(true);
    try {
      const res: any = await postStub(`/sensor/explain/${selectedPrediction}`, {});
      setExplanation(res?.data);
    } catch (e: any) { setExplanation({ compatible: false, description: "Explanation failed." }); }
    finally { setExplaining(false); }
  };

  useEffect(() => {
    const workflow = useAppStore.getState().currentWorkflow;
    const analysisId = workflow?.analyses?.sensor?.id;
    if (!analysisId) return;
    getStub(`/sensor/results/${analysisId}?page=1&page_size=50`).then((res: any) => {
      if (res?.status === "ok") setResults(res?.data?.results ?? []);
    }).catch(() => undefined);
  }, []);

  return (
    <div>
      <PageHeader title="Machine Sensor Analysis"
        description="Exploratory analysis, anomaly detection, and explainability for industrial sensor data. Supports Isolation Forest, SVM, Autoencoder, Random Forest, LSTM, and GRU." />

      {datasets.length === 0 ? (
        <EmptyState icon={<Activity className="w-12 h-12" />} title="No Sensor Datasets"
          message="Upload sensor CSV/XLSX/JSON files in Dataset Management first, then map columns (machine_id, timestamp, sensor_columns, anomaly_label)." />
      ) : (
        <div className="space-y-4">
          {/* Dataset + model selector */}
          <Card>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Sensor Dataset</label>
                <select value={selectedDataset} onChange={e => { setSelectedDataset(e.target.value); setEda(null); }}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                  <option value="">— Select dataset —</option>
                  {datasets.map(d => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.n_records} recs{d.has_timestamp ? ", temporal" : ""}{d.has_labels ? ", labeled" : ""})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Model</label>
                <select value={modelName} onChange={e => setModelName(e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                  {models.map(m => <option key={m.name} value={m.name}>{m.label}</option>)}
                </select>
                {selectedModelInfo && <p className="text-xs text-slate-500 mt-1">{selectedModelInfo.description}</p>}
                {selectedModelInfo?.requires_labels && <p className="text-xs text-amber-400 mt-1">⚠ Requires labels (anomaly_label column mapped)</p>}
                {selectedModelInfo?.requires_temporal && <p className="text-xs text-amber-400 mt-1">⚠ Requires temporal data (timestamp column mapped)</p>}
              </div>
            </div>
          </Card>

          {/* Tab bar */}
          <div className="flex gap-2 border-b border-slate-700 pb-1 flex-wrap">
            {([
              { key: "eda", label: "Exploratory", icon: BarChart3 },
              { key: "analyze", label: "Run Inference", icon: Play },
              { key: "train", label: "Train Model", icon: Beaker },
              { key: "experiments", label: "Experiments", icon: History },
              { key: "results", label: "Predictions", icon: ChevronRight },
            ] as { key: Tab; label: string; icon: any }[]).map(t => {
              const Icon = t.icon;
              return (
                <button key={t.key} onClick={() => setTab(t.key)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 text-sm rounded-t transition-colors ${tab === t.key ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"}`}>
                  <Icon className="w-4 h-4" /> {t.label}
                </button>
              );
            })}
          </div>

          {error && <Card className="border-red-700"><p className="text-sm text-red-400">{error}</p></Card>}

          {/* --- EDA tab --- */}
          {tab === "eda" && (
            <div className="space-y-4">
              <Card>
                <Button onClick={handleLoadEDA} disabled={loadingEda || !selectedDataset}>
                  {loadingEda ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Loading...</> : <><BarChart3 className="w-4 h-4 inline mr-1" /> Run Exploratory Analysis</>}
                </Button>
              </Card>

              {eda && (
                <div className="space-y-4">
                  <Card>
                    <h3 className="text-sm font-semibold text-slate-300 mb-3">Dataset Overview</h3>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                      <div><span className="text-slate-500">Records:</span> {eda.n_records}</div>
                      <div><span className="text-slate-500">Columns:</span> {eda.n_columns}</div>
                      <div><span className="text-slate-500">Sensors:</span> {eda.n_sensor_columns}</div>
                      <div><span className="text-slate-500">Machines:</span> {eda.n_machines ?? "N/A"}</div>
                      <div><span className="text-slate-500">Duplicates:</span> {eda.n_duplicates}</div>
                      <div><span className="text-slate-500">Temporal:</span> {eda.time_info?.has_temporal ? "Yes" : "No"}</div>
                      <div><span className="text-slate-500">Labels:</span> {eda.has_labels ? "Yes" : "No"}</div>
                      {eda.constant_sensors?.length > 0 && <div className="text-amber-400">Constant: {eda.constant_sensors.join(", ")}</div>}
                    </div>
                    {eda.time_info && (
                      <div className="mt-3 text-xs text-slate-500">
                        Time range: {eda.time_info.start} → {eda.time_info.end} | Median interval: {eda.time_info.median_interval_seconds?.toFixed(1)}s
                      </div>
                    )}
                  </Card>

                  {eda.statistics && (
                    <Card>
                      <h3 className="text-sm font-semibold text-slate-300 mb-3">Sensor Statistics</h3>
                      <div className="overflow-x-auto">
                        <table className="w-full text-xs">
                          <thead><tr className="text-slate-400 border-b border-slate-700">
                            <th className="text-left py-1 px-2">Sensor</th>
                            <th className="text-right py-1 px-2">Count</th>
                            <th className="text-right py-1 px-2">Missing</th>
                            <th className="text-right py-1 px-2">Mean</th>
                            <th className="text-right py-1 px-2">Std</th>
                            <th className="text-right py-1 px-2">Min</th>
                            <th className="text-right py-1 px-2">Median</th>
                            <th className="text-right py-1 px-2">Max</th>
                          </tr></thead>
                          <tbody>
                            {Object.entries(eda.statistics).map(([col, s]: [string, any]) => (
                              <tr key={col} className="border-b border-slate-800 text-slate-300">
                                <td className="py-1 px-2 font-mono">{col}</td>
                                <td className="text-right py-1 px-2">{s.count}</td>
                                <td className="text-right py-1 px-2 text-amber-400">{s.missing}</td>
                                <td className="text-right py-1 px-2">{s.mean?.toFixed(2)}</td>
                                <td className="text-right py-1 px-2">{s.std?.toFixed(2)}</td>
                                <td className="text-right py-1 px-2">{s.min?.toFixed(2)}</td>
                                <td className="text-right py-1 px-2">{s.median?.toFixed(2)}</td>
                                <td className="text-right py-1 px-2">{s.max?.toFixed(2)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </Card>
                  )}

                  {eda.correlation_matrix && Object.keys(eda.correlation_matrix).length > 1 && (
                    <Card>
                      <h3 className="text-sm font-semibold text-slate-300 mb-3">Correlation Matrix</h3>
                      <div className="overflow-x-auto">
                        <table className="text-xs">
                          <thead><tr className="text-slate-400">
                            <th></th>
                            {Object.keys(eda.correlation_matrix).map(col => <th key={col} className="text-right py-1 px-2 font-mono text-[10px]">{col.slice(0, 8)}</th>)}
                          </tr></thead>
                          <tbody>
                            {Object.entries(eda.correlation_matrix).map(([row, vals]: [string, any]) => (
                              <tr key={row} className="text-slate-300">
                                <td className="py-1 px-2 font-mono text-[10px] text-slate-400">{row.slice(0, 8)}</td>
                                {Object.values(vals).map((v: any, i: number) => (
                                  <td key={i} className={`text-right py-1 px-2 ${v !== null && Math.abs(v) > 0.7 ? "text-amber-400" : ""}`}>
                                    {v !== null ? v.toFixed(2) : "-"}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p className="text-xs text-slate-500 mt-2">Correlation shows statistical association, not causality.</p>
                    </Card>
                  )}
                </div>
              )}
            </div>
          )}

          {/* --- Analyze tab --- */}
          {tab === "analyze" && (
            <div className="space-y-4">
              <Card>
                <Button onClick={handleAnalyze} disabled={running || !selectedDataset}>
                  {running ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Running...</> : <><Play className="w-4 h-4 inline mr-1" /> Run Inference</>}
                </Button>
              </Card>

              {result && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Analysis Result</h3>
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-4 text-sm">
                    <div><span className="text-slate-500">Status:</span> <span className={result.status === "completed" ? "text-green-400" : "text-red-400"}>{result.status}</span></div>
                    <div><span className="text-slate-500">Model:</span> {result.model_name}</div>
                    <div><span className="text-slate-500">Processed:</span> {result.n_processed}</div>
                    <div><span className="text-slate-500">Anomalies:</span> <span className="text-red-400">{result.n_anomalies}</span></div>
                    <div><span className="text-slate-500">Temporal:</span> {result.has_temporal ? "Yes" : "No"}</div>
                  </div>
                  {result.sensor_columns && <p className="text-xs text-slate-500 mt-2">Sensors: {result.sensor_columns.join(", ")}</p>}
                  {result.error && <p className="text-sm text-red-400 mt-2">{result.error}</p>}
                </Card>
              )}

              {results.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Predictions ({results.length} shown)</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead><tr className="text-slate-400 border-b border-slate-700">
                        <th className="text-left py-1 px-2">Record</th>
                        <th className="text-left py-1 px-2">Machine</th>
                        <th className="text-left py-1 px-2">Prediction</th>
                        <th className="text-right py-1 px-2">Score</th>
                        <th className="text-left py-1 px-2">Model</th>
                      </tr></thead>
                      <tbody>
                        {results.slice(0, 50).map((r, i) => (
                          <tr key={i} onClick={() => handleSelectPrediction(r.id)}
                            className={`border-b border-slate-800 cursor-pointer hover:bg-slate-800 ${selectedPrediction === r.id ? "bg-blue-900/30" : ""}`}>
                            <td className="py-1 px-2 text-slate-400">{r.source_record_id}</td>
                            <td className="py-1 px-2 text-slate-400">{r.machine_id ?? "-"}</td>
                            <td className="py-1 px-2"><span className={r.prediction === "anomaly" ? "text-red-400" : "text-green-400"}>{r.prediction}</span></td>
                            <td className="text-right py-1 px-2 text-slate-400">{r.anomaly_score?.toFixed(4)}</td>
                            <td className="py-1 px-2 text-slate-500">{r.model_name}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}
            </div>
          )}

          {/* --- Train tab --- */}
          {tab === "train" && (
            <div className="space-y-4">
              <Card>
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Training Configuration</h3>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Test Ratio</label>
                    <input type="number" step="0.05" min="0.1" max="0.5" value={trainParams.test_ratio}
                      onChange={e => setTrainParams({ ...trainParams, test_ratio: parseFloat(e.target.value) || 0.2 })}
                      className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200" />
                  </div>
                </div>
                <p className="text-xs text-slate-500 mt-2">Training uses group-aware splitting by machine_id to prevent leakage.</p>
                <div className="mt-3">
                  <Button onClick={handleTrain} disabled={training || !selectedDataset}>
                    {training ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Training...</> : <><Beaker className="w-4 h-4 inline mr-1" /> Start Training</>}
                  </Button>
                </div>
                {selectedModelInfo?.requires_labels && (
                  <p className="text-xs text-amber-400 mt-2">⚠ This model requires labeled data (anomaly_label column mapped).</p>
                )}
              </Card>

              {trainResult && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Training Result</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                    <div><span className="text-slate-500">Status:</span> <span className={trainResult.status === "completed" ? "text-green-400" : "text-red-400"}>{trainResult.status}</span></div>
                    {trainResult.train_size && <div><span className="text-slate-500">Train:</span> {trainResult.train_size}</div>}
                    {trainResult.test_size && <div><span className="text-slate-500">Test:</span> {trainResult.test_size}</div>}
                  </div>
                  {trainResult.test_metrics && (
                    <div className="mt-3 flex gap-4 text-xs">
                      {trainResult.test_metrics.test_accuracy !== undefined && <span>Accuracy: {(trainResult.test_metrics.test_accuracy * 100).toFixed(1)}%</span>}
                      {trainResult.test_metrics.test_f1 !== undefined && <span>F1: {trainResult.test_metrics.test_f1.toFixed(3)}</span>}
                    </div>
                  )}
                  {trainResult.error && <p className="text-sm text-red-400 mt-2">{trainResult.error}</p>}
                </Card>
              )}
            </div>
          )}

          {/* --- Experiments tab --- */}
          {tab === "experiments" && (
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">Experiment History</h3>
              {experiments.length === 0 ? (
                <p className="text-sm text-slate-500">No experiments yet. Train a model or run inference to see results here.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead><tr className="text-slate-400 border-b border-slate-700">
                      <th className="text-left py-2 px-2">Model</th>
                      <th className="text-left py-2 px-2">Task</th>
                      <th className="text-left py-2 px-2">Status</th>
                      <th className="text-right py-2 px-2">Records</th>
                      <th className="text-left py-2 px-2">Created</th>
                      <th className="text-left py-2 px-2">Metrics</th>
                    </tr></thead>
                    <tbody>
                      {experiments.map((e, i) => (
                        <tr key={i} className="border-b border-slate-800 text-slate-300">
                          <td className="py-2 px-2">{e.model_name}</td>
                          <td className="py-2 px-2">{e.task}</td>
                          <td className="py-2 px-2"><span className={`px-2 py-0.5 rounded text-xs ${e.status === "completed" ? "bg-green-900 text-green-300" : e.status === "failed" ? "bg-red-900 text-red-300" : "bg-blue-900 text-blue-300"}`}>{e.status}</span></td>
                          <td className="py-2 px-2 text-right">{e.n_records_processed}</td>
                          <td className="py-2 px-2 text-xs text-slate-500">{e.created_at?.slice(0, 19)}</td>
                          <td className="py-2 px-2 text-xs">
                            {e.metrics?.test_accuracy !== undefined ? `Acc: ${(e.metrics.test_accuracy * 100).toFixed(1)}%` :
                             e.metrics?.n_anomalies !== undefined ? `Anomalies: ${e.metrics.n_anomalies}` : "-"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          )}

          {/* --- Results / prediction detail tab --- */}
          {tab === "results" && (
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">Prediction History</h3>
              {results.length === 0 ? (
                <p className="text-sm text-slate-500">Run inference first to see predictions.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead><tr className="text-slate-400 border-b border-slate-700">
                      <th className="text-left py-1 px-2">Record</th>
                      <th className="text-left py-1 px-2">Machine</th>
                      <th className="text-left py-1 px-2">Prediction</th>
                      <th className="text-right py-1 px-2">Score</th>
                      <th className="text-left py-1 px-2">Model</th>
                    </tr></thead>
                    <tbody>
                      {results.map((r, i) => (
                        <tr key={i} onClick={() => handleSelectPrediction(r.id)}
                          className={`border-b border-slate-800 cursor-pointer hover:bg-slate-800 ${selectedPrediction === r.id ? "bg-blue-900/30" : ""}`}>
                          <td className="py-1 px-2 text-slate-400">{r.source_record_id}</td>
                          <td className="py-1 px-2 text-slate-400">{r.machine_id ?? "-"}</td>
                          <td className="py-1 px-2"><span className={r.prediction === "anomaly" ? "text-red-400" : "text-green-400"}>{r.prediction}</span></td>
                          <td className="text-right py-1 px-2 text-slate-400">{r.anomaly_score?.toFixed(4)}</td>
                          <td className="py-1 px-2 text-slate-500">{r.model_name}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          )}

          {/* --- Prediction detail modal --- */}
          {selectedPrediction && predictionDetail && (
            <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50 p-4" onClick={() => setSelectedPrediction(null)}>
              <div className="bg-slate-900 rounded-lg border border-slate-700 max-w-2xl w-full max-h-[80vh] overflow-y-auto p-6" onClick={e => e.stopPropagation()}>
                <div className="flex justify-between items-start mb-4">
                  <h3 className="text-lg font-semibold text-white">Sensor Prediction Detail</h3>
                  <button onClick={() => setSelectedPrediction(null)} className="text-slate-500 hover:text-white"><X className="w-5 h-5" /></button>
                </div>

                <div className="space-y-2 text-sm">
                  <DetailRow label="Prediction" value={predictionDetail.prediction} highlight />
                  <DetailRow label="Anomaly Score" value={predictionDetail.anomaly_score?.toFixed(6)} />
                  <DetailRow label="Model" value={predictionDetail.model_name} />
                  <DetailRow label="Source Record" value={predictionDetail.source_record_id} />
                  <DetailRow label="Machine ID" value={predictionDetail.machine_id} />
                  <DetailRow label="Verification" value={predictionDetail.verification_status} />
                  <DetailRow label="Timestamp" value={predictionDetail.timestamp?.slice(0, 19)} />
                  <DetailRow label="Source File" value={predictionDetail.source_file} />

                  {predictionDetail.sensor_values && (
                    <div className="mt-3">
                      <p className="text-xs text-slate-500 mb-1">Sensor Measurements:</p>
                      <div className="grid grid-cols-2 gap-2">
                        {Object.entries(predictionDetail.sensor_values).map(([k, v]: [string, any]) => (
                          <div key={k} className="flex justify-between bg-slate-800 rounded px-2 py-1 text-xs">
                            <span className="text-slate-400">{k}:</span>
                            <span className="text-slate-200">{v?.toFixed?.(2) ?? v}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {predictionDetail.label !== null && predictionDetail.label !== undefined && (
                    <DetailRow label="True Label" value={predictionDetail.label} />
                  )}
                </div>

                {/* Explainability */}
                <div className="mt-4 pt-4 border-t border-slate-800">
                  <div className="flex items-center gap-3 mb-2">
                    <Microscope className="w-4 h-4 text-blue-400" />
                    <h4 className="text-sm font-semibold text-slate-300">Explainability</h4>
                    <Button variant="secondary" onClick={handleExplain} disabled={explaining}>
                      {explaining ? <><Loader2 className="w-3 h-3 inline mr-1 animate-spin" /> Generating...</> : "Generate Explanation"}
                    </Button>
                  </div>
                  {explanation && (
                    <div className="bg-slate-800 rounded-lg p-3 text-sm">
                      {explanation.compatible ? (
                        <>
                          <p className="text-slate-300"><span className="text-slate-500">Method:</span> {explanation.method}</p>
                          {explanation.feature_importance && (
                            <div className="mt-2 space-y-1">
                              <p className="text-xs text-slate-500">Feature Importance:</p>
                              {Object.entries(explanation.feature_importance).sort((a: any, b: any) => b[1] - a[1]).map(([k, v]: [string, any]) => (
                                <div key={k} className="flex items-center gap-2 text-xs">
                                  <span className="text-slate-400 w-32 truncate">{k}</span>
                                  <div className="flex-1 bg-slate-900 rounded h-4 overflow-hidden">
                                    <div className="h-full bg-blue-500 rounded" style={{ width: `${v * 100}%` }} />
                                  </div>
                                  <span className="text-slate-300 w-12 text-right">{v.toFixed(3)}</span>
                                </div>
                              ))}
                            </div>
                          )}
                          <p className="text-xs text-slate-500 mt-2">{explanation.description}</p>
                        </>
                      ) : (
                        <p className="text-slate-400">{explanation.description}</p>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function DetailRow({ label, value, highlight }: { label: string; value: any; highlight?: boolean }) {
  if (!value && value !== 0) return null;
  return (
    <div className="flex justify-between">
      <span className="text-slate-500">{label}:</span>
      <span className={highlight ? "text-white font-medium" : "text-slate-300"}>{String(value)}</span>
    </div>
  );
}
