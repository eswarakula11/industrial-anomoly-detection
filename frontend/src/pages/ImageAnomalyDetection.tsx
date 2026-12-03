/** Image Anomaly Detection page — Phase 4: full pipeline with training, inference, prediction detail, explainability. */

import { useState, useEffect, useCallback } from "react";
import { Image as ImageIcon, Play, Loader2, Beaker, ChevronRight, X, Microscope, History } from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { ProtectedImage } from "@/components/auth/ProtectedImage";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { postStub, getStub } from "@/services/api";
import { ArchitectureButton } from "@/components/graph/ArchitectureButton";
import { useWorkflow } from "@/hooks/useWorkflow";
import { useAppStore } from "@/stores/appStore";

type Tab = "analyze" | "train" | "experiments" | "results";

export default function ImageAnomalyDetection() {
  const { datasetId } = useWorkflow();
  const [tab, setTab] = useState<Tab>("analyze");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [selectedDataset, setSelectedDataset] = useState("");
  const [modelName, setModelName] = useState("patchcore");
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
  const [trainParams, setTrainParams] = useState({
    epochs: 10, learning_rate: 0.001, batch_size: 16,
    split_method: "random", test_ratio: 0.2,
  });
  const [trainResult, setTrainResult] = useState<any>(null);

  // Load datasets and models on mount
  useEffect(() => {
    getStub("/image/datasets").then((res: any) => setDatasets(res?.data ?? [])).catch(() => setDatasets([]));
    getStub("/image/models").then((res: any) => setModels(res?.data ?? [])).catch(() => setModels([]));
    loadExperiments();
  }, []);

  useEffect(() => {
    if (!selectedDataset && datasetId) setSelectedDataset(datasetId);
  }, [datasetId, selectedDataset]);

  useEffect(() => {
    const cached = useAppStore.getState().getPageCache("image");
    if (cached) {
      if (cached.result) setResult(cached.result);
      if (cached.results) setResults(cached.results);
      if (cached.experiments) setExperiments(cached.experiments);
    }
  }, []);

  useEffect(() => {
    const workflow = useAppStore.getState().currentWorkflow;
    const analysisId = workflow?.analyses?.image?.id;
    if (!analysisId) return;
    getStub(`/image/results/${analysisId}?page=1&page_size=50`).then((res: any) => {
      if (res?.status === "ok") setResults(res?.data?.results ?? []);
    }).catch(() => undefined);
  }, []);

  const loadExperiments = useCallback(async () => {
    try {
      const res: any = await getStub("/image/experiments");
      setExperiments(res?.data ?? []);
    } catch { setExperiments([]); }
  }, []);

  const selectedDatasetInfo = datasets.find(d => d.id === selectedDataset);
  const selectedModelInfo = models.find(m => m.name === modelName);

  // --- Analyze (inference) ---
  const handleAnalyze = async () => {
    if (!selectedDataset) return;
    setRunning(true); setError(""); setResult(null); setResults([]);
    try {
      const res: any = await postStub("/image/analyze", { dataset_id: selectedDataset, model_name: modelName, params: {} });
      setResult(res?.data);
      if (res?.data?.analysis_id) {
        const r: any = await getStub(`/image/results/${res.data.analysis_id}?page=1&page_size=50`);
        setResults(r?.data?.results ?? []);
      }
    } catch (e: any) {
      setError(e?.error?.message || "Analysis failed");
    } finally {
      setRunning(false);
    }
  };

  // --- Train ---
  const handleTrain = async () => {
    if (!selectedDataset) return;
    setTraining(true); setError(""); setTrainResult(null);
    try {
      const res: any = await postStub("/image/train", {
        dataset_id: selectedDataset,
        model_name: modelName,
        params: trainParams,
      });
      setTrainResult(res?.data);
      loadExperiments();
    } catch (e: any) {
      setError(e?.error?.message || "Training failed");
    } finally {
      setTraining(false);
    }
  };

  // --- Prediction detail ---
  const handleSelectPrediction = async (predId: string) => {
    setSelectedPrediction(predId);
    setPredictionDetail(null); setExplanation(null);
    try {
      const res: any = await getStub(`/image/prediction/${predId}`);
      setPredictionDetail(res?.data);
    } catch { setPredictionDetail(null); }
  };

  // --- Explain ---
  const handleExplain = async () => {
    if (!selectedPrediction) return;
    setExplaining(true);
    try {
      const res: any = await postStub(`/image/explain/${selectedPrediction}`, {});
      setExplanation(res?.data);
    } catch (e: any) {
      setExplanation({ compatible: false, description: "Explanation generation failed." });
    } finally {
      setExplaining(false);
    }
  };

  useEffect(() => {
    useAppStore.getState().setPageCache("image", { result, results, experiments });
  }, [result, results, experiments]);

  return (
    <div>
      <PageHeader title="Image Anomaly Detection"
        description="Detect anomalies in industrial images. Train supervised models or run unsupervised PatchCore inference. View predictions with explainability." />

      {datasets.length === 0 ? (
        <EmptyState icon={<ImageIcon className="w-12 h-12" />} title="No Image Datasets"
          message="Upload image files (JPG, PNG, TIFF, BMP) or a CSV with image_path column in Dataset Management first." />
      ) : (
        <div className="space-y-4">
          {/* Dataset + model selector */}
          <Card>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Image Dataset</label>
                <select value={selectedDataset} onChange={e => setSelectedDataset(e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                  <option value="">— Select dataset —</option>
                  {datasets.map(d => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.n_files} files{d.has_labels ? ", labeled" : ", unlabeled"})
                    </option>
                  ))}
                </select>
                {selectedDatasetInfo?.label_distribution && (
                  <div className="mt-2 flex gap-2 flex-wrap">
                    {Object.entries(selectedDatasetInfo.label_distribution).map(([label, count]) => (
                      <span key={label} className="text-xs px-2 py-0.5 rounded bg-slate-700 text-slate-300">
                        {label}: {count as number}
                      </span>
                    ))}
                  </div>
                )}
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Model</label>
                <select value={modelName} onChange={e => setModelName(e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                  {models.map(m => (
                    <option key={m.name} value={m.name}>{m.label}</option>
                  ))}
                </select>
                {selectedModelInfo && (
                  <p className="text-xs text-slate-500 mt-1">{selectedModelInfo.description}</p>
                )}
                {selectedModelInfo?.requires_labels && !selectedDatasetInfo?.has_labels && (
                  <p className="text-xs text-red-400 mt-1">⚠ This model requires labels. The selected dataset has no label column mapped.</p>
                )}
              </div>
            </div>
          </Card>

          {/* Tab bar */}
          <div className="flex gap-2 border-b border-slate-700 pb-1">
            {([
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

          {/* --- Inference tab --- */}
          {tab === "analyze" && (
            <div className="space-y-4">
              <Card>
                <Button onClick={handleAnalyze} disabled={running || !selectedDataset}>
                  {running ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Running...</> : <><Play className="w-4 h-4 inline mr-1" /> Run Inference</>}
                </Button>
                <ArchitectureButton modelName={modelName} />
              </Card>

              {result && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Analysis Result</h3>
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-4 text-sm">
                    <div><span className="text-slate-500">Status:</span> <span className="text-green-400">{result.status}</span></div>
                    <div><span className="text-slate-500">Model:</span> {result.model_name}</div>
                    <div><span className="text-slate-500">Processed:</span> {result.n_processed}</div>
                    <div><span className="text-slate-500">Anomalies:</span> <span className="text-red-400">{result.n_anomalies}</span></div>
                    <div><span className="text-slate-500">Normal:</span> <span className="text-green-400">{result.n_normal}</span></div>
                  </div>
                  {result.analysis_id && <p className="text-xs text-slate-500 mt-2">Analysis ID: {result.analysis_id}</p>}
                </Card>
              )}

              {results.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Predictions ({results.length} shown)</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
                    {results.map((r, i) => (
                      <div key={i} onClick={() => handleSelectPrediction(r.id)}
                        className="bg-slate-900 rounded-lg p-2 border border-slate-800 cursor-pointer hover:border-slate-600 transition-colors">
                        {r.localization_url && (
                          <img src={r.localization_url} alt="anomaly" className="w-full h-24 object-cover rounded mb-1" />
                        )}
                        <div className="flex items-center justify-between text-xs">
                          <span className={r.prediction === "anomaly" ? "text-red-400 font-medium" : "text-green-400"}>{r.prediction}</span>
                          <span className="text-slate-500">{r.anomaly_score?.toFixed(3)}</span>
                        </div>
                        <p className="text-xs text-slate-600 truncate mt-1" title={r.source_record_id}>{r.source_record_id}</p>
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </div>
          )}

          {/* --- Training tab --- */}
          {tab === "train" && (
            <div className="space-y-4">
              <Card>
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Training Configuration</h3>
                <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Epochs</label>
                    <input type="number" value={trainParams.epochs} onChange={e => setTrainParams({ ...trainParams, epochs: parseInt(e.target.value) || 10 })}
                      className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200" />
                  </div>
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Learning Rate</label>
                    <input type="number" step="0.0001" value={trainParams.learning_rate} onChange={e => setTrainParams({ ...trainParams, learning_rate: parseFloat(e.target.value) || 0.001 })}
                      className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200" />
                  </div>
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Batch Size</label>
                    <input type="number" value={trainParams.batch_size} onChange={e => setTrainParams({ ...trainParams, batch_size: parseInt(e.target.value) || 16 })}
                      className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200" />
                  </div>
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Split Method</label>
                    <select value={trainParams.split_method} onChange={e => setTrainParams({ ...trainParams, split_method: e.target.value })}
                      className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200">
                      <option value="random">Random</option>
                      <option value="by_machine">By Machine ID</option>
                      <option value="by_inspection">By Inspection ID</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Test Ratio</label>
                    <input type="number" step="0.05" min="0.1" max="0.5" value={trainParams.test_ratio} onChange={e => setTrainParams({ ...trainParams, test_ratio: parseFloat(e.target.value) || 0.2 })}
                      className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200" />
                  </div>
                </div>
                <div className="mt-4">
                  <Button onClick={handleTrain} disabled={training || !selectedDataset}>
                    {training ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Training...</> : <><Beaker className="w-4 h-4 inline mr-1" /> Start Training</>}
                  </Button>
                </div>
                {selectedModelInfo?.requires_labels && !selectedDatasetInfo?.has_labels && (
                  <p className="text-xs text-red-400 mt-2">⚠ This model requires labels. Map a label column in Dataset Management before training.</p>
                )}
              </Card>

              {trainResult && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Training Result</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                    <div><span className="text-slate-500">Status:</span> <span className={trainResult.status === "completed" ? "text-green-400" : "text-red-400"}>{trainResult.status}</span></div>
                    {trainResult.n_images && <div><span className="text-slate-500">Images:</span> {trainResult.n_images}</div>}
                    {trainResult.n_classes && <div><span className="text-slate-500">Classes:</span> {trainResult.n_classes}</div>}
                    {trainResult.split_counts && <div><span className="text-slate-500">Split:</span> {trainResult.split_counts.train}/{trainResult.split_counts.val}/{trainResult.split_counts.test}</div>}
                  </div>
                  {trainResult.classes && <p className="text-xs text-slate-500 mt-2">Classes: {trainResult.classes.join(", ")}</p>}
                  {trainResult.test_metrics && (
                    <div className="mt-3">
                      <p className="text-xs text-slate-500 mb-1">Test Set Metrics:</p>
                      <div className="flex gap-4 text-xs">
                        {trainResult.test_metrics.test_accuracy !== undefined && <span>Accuracy: {(trainResult.test_metrics.test_accuracy * 100).toFixed(1)}%</span>}
                        {trainResult.test_metrics.test_f1 !== undefined && <span>F1: {trainResult.test_metrics.test_f1.toFixed(3)}</span>}
                        {trainResult.test_metrics.test_precision !== undefined && <span>Precision: {trainResult.test_metrics.test_precision.toFixed(3)}</span>}
                        {trainResult.test_metrics.test_recall !== undefined && <span>Recall: {trainResult.test_metrics.test_recall.toFixed(3)}</span>}
                      </div>
                    </div>
                  )}
                  {trainResult.error && <p className="text-sm text-red-400 mt-2">{trainResult.error}</p>}
                  {trainResult.message && <p className="text-xs text-slate-500 mt-2">{trainResult.message}</p>}
                  {trainResult.experiment_id && <p className="text-xs text-slate-500 mt-1">Experiment ID: {trainResult.experiment_id}</p>}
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
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-700">
                        <th className="text-left py-2 px-2">Model</th>
                        <th className="text-left py-2 px-2">Task</th>
                        <th className="text-left py-2 px-2">Status</th>
                        <th className="text-right py-2 px-2">Images</th>
                        <th className="text-left py-2 px-2">Created</th>
                        <th className="text-left py-2 px-2">Metrics</th>
                      </tr>
                    </thead>
                    <tbody>
                      {experiments.map((e, i) => (
                        <tr key={i} className="border-b border-slate-800 text-slate-300">
                          <td className="py-2 px-2">{e.model_name}</td>
                          <td className="py-2 px-2">{e.task}</td>
                          <td className="py-2 px-2">
                            <span className={`px-2 py-0.5 rounded text-xs ${e.status === "completed" ? "bg-green-900 text-green-300" : e.status === "failed" ? "bg-red-900 text-red-300" : "bg-blue-900 text-blue-300"}`}>
                              {e.status}
                            </span>
                          </td>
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
            <div className="space-y-4">
              {results.length === 0 ? (
                <Card><p className="text-sm text-slate-500">Run inference first to see predictions. Switch to "Run Inference" tab.</p></Card>
              ) : (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Prediction History ({results.length})</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
                    {results.map((r, i) => (
                      <div key={i} onClick={() => handleSelectPrediction(r.id)}
                        className={`bg-slate-900 rounded-lg p-2 border cursor-pointer hover:border-slate-600 transition-colors ${selectedPrediction === r.id ? "border-blue-500" : "border-slate-800"}`}>
                        {r.localization_url && <img src={r.localization_url} alt="anomaly" className="w-full h-24 object-cover rounded mb-1" />}
                        <div className="flex items-center justify-between text-xs">
                          <span className={r.prediction === "anomaly" ? "text-red-400 font-medium" : "text-green-400"}>{r.prediction}</span>
                          <span className="text-slate-500">{r.anomaly_score?.toFixed(3)}</span>
                        </div>
                        <p className="text-xs text-slate-600 truncate mt-1" title={r.source_record_id}>{r.source_record_id}</p>
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </div>
          )}

          {/* --- Prediction detail modal --- */}
          {selectedPrediction && predictionDetail && (
            <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50 p-4" onClick={() => setSelectedPrediction(null)}>
              <div className="bg-slate-900 rounded-lg border border-slate-700 max-w-3xl w-full max-h-[80vh] overflow-y-auto p-6" onClick={e => e.stopPropagation()}>
                <div className="flex justify-between items-start mb-4">
                  <h3 className="text-lg font-semibold text-white">Prediction Detail</h3>
                  <button onClick={() => setSelectedPrediction(null)} className="text-slate-500 hover:text-white"><X className="w-5 h-5" /></button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {/* Image preview */}
                  <div>
                    {predictionDetail.localization_url && (
                      <ProtectedImage src={predictionDetail.localization_url} alt="anomaly map" className="w-full rounded-lg" />
                    )}
                    {predictionDetail.gradcam_url && (
                      <ProtectedImage src={predictionDetail.gradcam_url} alt="gradcam" className="w-full rounded-lg mt-2" />
                    )}
                    {!predictionDetail.localization_url && !predictionDetail.gradcam_url && (
                      <div className="bg-slate-800 rounded-lg p-8 text-center text-slate-500 text-sm">
                        No visual explanation available for this prediction.
                      </div>
                    )}
                  </div>

                  {/* Metadata */}
                  <div className="space-y-2 text-sm">
                    <DetailRow label="Prediction" value={predictionDetail.prediction} highlight />
                    <DetailRow label="Anomaly Score" value={predictionDetail.anomaly_score?.toFixed(6)} />
                    <DetailRow label="Model" value={predictionDetail.model_name} />
                    <DetailRow label="Source Record ID" value={predictionDetail.source_record_id} />
                    <DetailRow label="Source File" value={predictionDetail.source_file} />
                    <DetailRow label="Machine ID" value={predictionDetail.machine_id} />
                    <DetailRow label="Verification" value={predictionDetail.verification_status} />
                    {predictionDetail.image_record && (
                      <>
                        <DetailRow label="Image Width" value={predictionDetail.image_record.width} />
                        <DetailRow label="Image Height" value={predictionDetail.image_record.height} />
                        <DetailRow label="Original Label" value={predictionDetail.image_record.label} />
                      </>
                    )}
                    <DetailRow label="Timestamp" value={predictionDetail.timestamp?.slice(0, 19)} />
                    <DetailRow label="Analysis ID" value={predictionDetail.analysis_id} />
                  </div>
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
                          {explanation.explanation_url && <img src={explanation.explanation_url} alt="explanation" className="mt-2 w-full rounded-lg" />}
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
