/** Industrial Text Analysis page — Phase 6: NER, relations, classification, entity review, semantic search. */

import { useState, useEffect, useCallback } from "react";
import { FileText, Play, Loader2, Search, ChevronRight, X, Microscope, History, BarChart3, CheckCircle2, XCircle, Edit3 } from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { postStub, getStub, patchStub } from "@/services/api";
import { ArchitectureButton } from "@/components/graph/ArchitectureButton";
import { useWorkflow } from "@/hooks/useWorkflow";
import { useAppStore } from "@/stores/appStore";

type Tab = "analyze" | "entities" | "summary" | "search" | "experiments";

const ENTITY_COLORS: Record<string, string> = {
  machine: "bg-blue-900 text-blue-200",
  component: "bg-cyan-900 text-cyan-200",
  fault: "bg-red-900 text-red-200",
  symptom: "bg-orange-900 text-orange-200",
  failure_mode: "bg-red-950 text-red-300",
  maintenance_action: "bg-teal-900 text-teal-200",
  possible_cause: "bg-purple-900 text-purple-200",
};

const REVIEW_BADGES: Record<string, string> = {
  unreviewed: "bg-slate-700 text-slate-300",
  user_confirmed: "bg-green-900 text-green-300",
  user_corrected: "bg-amber-900 text-amber-300",
  rejected: "bg-red-900 text-red-300",
};

export default function TextAnalysis() {
  const { datasetId } = useWorkflow();
  const [tab, setTab] = useState<Tab>("analyze");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [methods, setMethods] = useState<any[]>([]);
  const [selectedDataset, setSelectedDataset] = useState("");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [records, setRecords] = useState<any[]>([]);
  const [error, setError] = useState("");
  const [entities, setEntities] = useState<any[]>([]);
  const [entityFilter, setEntityFilter] = useState({ entity_type: "", review_status: "" });
  const [selectedEntity, setSelectedEntity] = useState<any>(null);
  const [entityDetail, setEntityDetail] = useState<any>(null);
  const [summary, setSummary] = useState<any>(null);
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState<any[]>([]);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [reviewAction, setReviewAction] = useState<string | null>(null);
  const [correctedType, setCorrectedType] = useState("");
  const [correctedText, setCorrectedText] = useState("");

  useEffect(() => {
    getStub("/text/datasets").then((res: any) => setDatasets(res?.data ?? [])).catch(() => setDatasets([]));
    getStub("/text/methods").then((res: any) => setMethods(res?.data ?? [])).catch(() => setMethods([]));
    loadExperiments();
    loadSummary();
  }, []);

  useEffect(() => {
    const cached = useAppStore.getState().getPageCache("text");
    if (cached) {
      if (cached.result) setResult(cached.result);
      if (cached.records) setRecords(cached.records);
      if (cached.entities) setEntities(cached.entities);
      if (cached.summary) setSummary(cached.summary);
      if (cached.experiments) setExperiments(cached.experiments);
    }
  }, []);

  useEffect(() => {
    if (!selectedDataset && datasetId) setSelectedDataset(datasetId);
  }, [datasetId, selectedDataset]);

  const loadExperiments = useCallback(async () => {
    try { const res: any = await getStub("/text/experiments"); setExperiments(res?.data ?? []); }
    catch { setExperiments([]); }
  }, []);

  const loadSummary = useCallback(async () => {
    try { const res: any = await getStub("/text/summary"); setSummary(res?.data); }
    catch { setSummary(null); }
  }, []);

  const loadEntities = useCallback(async () => {
    const params = new URLSearchParams();
    if (selectedDataset) params.set("dataset_id", selectedDataset);
    if (entityFilter.entity_type) params.set("entity_type", entityFilter.entity_type);
    if (entityFilter.review_status) params.set("review_status", entityFilter.review_status);
    params.set("page_size", "100");
    try {
      const res: any = await getStub(`/text/entities?${params.toString()}`);
      setEntities(res?.data?.results ?? []);
    } catch { setEntities([]); }
  }, [selectedDataset, entityFilter]);

  useEffect(() => {
    if (tab === "entities") loadEntities();
    if (tab === "summary") loadSummary();
  }, [tab, loadEntities, loadSummary]);

  const handleAnalyze = async () => {
    if (!selectedDataset) return;
    setRunning(true); setError(""); setResult(null); setRecords([]);
    try {
      const res: any = await postStub("/text/analyze", { dataset_id: selectedDataset, model_name: "all-MiniLM-L6-v2", params: { max_records: 500 } });
      setResult(res?.data);
      if (res?.data?.analysis_id) {
        const r: any = await getStub(`/text/results/${res.data.analysis_id}?page=1&page_size=20`);
        setRecords(r?.data?.results ?? []);
      }
      loadExperiments(); loadSummary();
    } catch (e: any) { setError(e?.error?.message || "Analysis failed"); }
    finally { setRunning(false); }
  };

  const handleSearch = async () => {
    if (!query) return;
    try {
      const res: any = await postStub("/text/search", { query, top_k: 5, dataset_id: selectedDataset || undefined });
      setSearchResults(res?.data?.results ?? []);
    } catch { setSearchResults([]); }
  };

  const handleEntityClick = async (entId: string) => {
    setSelectedEntity(entId);
    setEntityDetail(null); setReviewAction(null);
    try {
      const res: any = await getStub(`/text/entities/${entId}`);
      setEntityDetail(res?.data);
    } catch { setEntityDetail(null); }
  };

  const handleReview = async (action: string) => {
    if (!selectedEntity) return;
    try {
      const body: any = { action };
      if (action === "correct") {
        body.corrected_type = correctedType || undefined;
        body.corrected_text = correctedText || undefined;
      }
      await patchStub(`/text/entities/${selectedEntity}`, body);
      // Refresh entity detail
      const res: any = await getStub(`/text/entities/${selectedEntity}`);
      setEntityDetail(res?.data);
      setReviewAction(null); setCorrectedType(""); setCorrectedText("");
      loadEntities(); loadSummary();
    } catch (e: any) { setError(e?.error?.message || "Review failed"); }
  };

  useEffect(() => {
    useAppStore.getState().setPageCache("text", { result, records, entities, summary, experiments });
  }, [result, records, entities, summary, experiments]);

  useEffect(() => {
    const workflow = useAppStore.getState().currentWorkflow;
    const analysisId = workflow?.analyses?.text?.id;
    if (!analysisId) return;
    getStub(`/text/results/${analysisId}?page=1&page_size=20`).then((res: any) => {
      if (res?.status === "ok") setRecords(res?.data?.results ?? []);
    }).catch(() => undefined);
  }, []);

  return (
    <div>
      <PageHeader title="Industrial Text Analysis"
        description="Entity extraction (NER), relation extraction, text classification, entity review, and semantic search for maintenance and fault documents." />

      {datasets.length === 0 ? (
        <EmptyState icon={<FileText className="w-12 h-12" />} title="No Text Datasets"
          message="Upload text files (TXT, CSV, DOCX, PDF) or CSV with text columns in Dataset Management first." />
      ) : (
        <div className="space-y-4">
          {/* Dataset selector */}
          <Card>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Text Dataset</label>
                <select value={selectedDataset} onChange={e => setSelectedDataset(e.target.value)}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                  <option value="">— Select dataset —</option>
                  {datasets.map(d => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.n_text_records ?? 0} texts{d.n_entities ? `, ${d.n_entities} entities` : ""})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Available NLP Methods</label>
                <div className="flex flex-wrap gap-1">
                  {methods.map(m => (
                    <span key={m.name} className="text-xs px-2 py-0.5 rounded bg-slate-700 text-slate-300" title={m.description}>
                      {m.label}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </Card>

          {/* Tab bar */}
          <div className="flex gap-2 border-b border-slate-700 pb-1 flex-wrap">
            {([
              { key: "analyze", label: "Analyze", icon: Play },
              { key: "entities", label: "Entities & Review", icon: ChevronRight },
              { key: "summary", label: "Summary", icon: BarChart3 },
              { key: "search", label: "Search", icon: Search },
              { key: "experiments", label: "Experiments", icon: History },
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

          {/* --- Analyze tab --- */}
          {tab === "analyze" && (
            <div className="space-y-4">
              <Card>
                <Button onClick={handleAnalyze} disabled={running || !selectedDataset}>
                  {running ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Running...</> : <><Play className="w-4 h-4 inline mr-1" /> Run Text Analysis</>}
                </Button>
              </Card>

              {result && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Analysis Result</h3>
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-4 text-sm">
                    <div><span className="text-slate-500">Status:</span> <span className={result.status === "completed" ? "text-green-400" : "text-red-400"}>{result.status}</span></div>
                    <div><span className="text-slate-500">Records:</span> {result.n_records}</div>
                    <div><span className="text-slate-500">Entities:</span> {result.n_entities}</div>
                    <div><span className="text-slate-500">Relations:</span> {result.n_relations}</div>
                    <div><span className="text-slate-500">Classified:</span> {result.n_classified}</div>
                  </div>
                  {result.error && <p className="text-sm text-red-400 mt-2">{result.error}</p>}
                </Card>
              )}

              {records.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Text Records ({records.length})</h3>
                  <div className="space-y-3 max-h-[600px] overflow-y-auto">
                    {records.map((r, i) => (
                      <div key={i} className="bg-slate-900 rounded-lg p-3 border border-slate-800">
                        <p className="text-sm text-slate-300">{r.text}</p>
                        {r.label && <p className="text-xs text-slate-500 mt-1">Category: <span className="text-blue-300">{r.label}</span></p>}
                        {r.entities?.length > 0 && (
                          <div className="flex flex-wrap gap-1 mt-2">
                            {r.entities.map((e: any, j: number) => (
                              <span key={j} onClick={() => handleEntityClick(e.id)}
                                className={`text-xs px-2 py-0.5 rounded cursor-pointer hover:opacity-80 ${ENTITY_COLORS[e.type] || "bg-slate-700 text-slate-300"}`}>
                                {e.type}: {e.text}
                                {e.review_status && e.review_status !== "unreviewed" && (
                                  <span className="ml-1 text-[10px]">{e.review_status === "user_confirmed" ? "✓" : e.review_status === "rejected" ? "✗" : "~"}</span>
                                )}
                              </span>
                            ))}
                          </div>
                        )}
                        <p className="text-xs text-slate-600 mt-1">Record: {r.source_record_id}{r.machine_id ? ` · Machine: ${r.machine_id}` : ""}</p>
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </div>
          )}

          {/* --- Entities & Review tab --- */}
          {tab === "entities" && (
            <div className="space-y-4">
              {/* Filters */}
              <Card>
                <div className="flex gap-4 flex-wrap">
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Entity Type</label>
                    <select value={entityFilter.entity_type} onChange={e => setEntityFilter({ ...entityFilter, entity_type: e.target.value })}
                      className="bg-slate-800 border border-slate-700 rounded-lg px-2 py-1 text-sm text-slate-200">
                      <option value="">All</option>
                      <option value="machine">Machine</option>
                      <option value="component">Component</option>
                      <option value="fault">Fault</option>
                      <option value="symptom">Symptom</option>
                      <option value="failure_mode">Failure Mode</option>
                      <option value="maintenance_action">Maintenance Action</option>
                      <option value="possible_cause">Possible Cause</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs text-slate-400 block mb-1">Review Status</label>
                    <select value={entityFilter.review_status} onChange={e => setEntityFilter({ ...entityFilter, review_status: e.target.value })}
                      className="bg-slate-800 border border-slate-700 rounded-lg px-2 py-1 text-sm text-slate-200">
                      <option value="">All</option>
                      <option value="unreviewed">Unreviewed</option>
                      <option value="user_confirmed">Confirmed</option>
                      <option value="user_corrected">Corrected</option>
                      <option value="rejected">Rejected</option>
                    </select>
                  </div>
                  <Button variant="secondary" onClick={loadEntities}>Refresh</Button>
                </div>
              </Card>

              {/* Entity list */}
              {entities.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Entities ({entities.length})</h3>
                  <div className="overflow-x-auto max-h-[400px] overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead><tr className="text-slate-400 border-b border-slate-700 sticky top-0 bg-slate-800">
                        <th className="text-left py-1 px-2">Type</th>
                        <th className="text-left py-1 px-2">Text</th>
                        <th className="text-left py-1 px-2">Method</th>
                        <th className="text-left py-1 px-2">Review</th>
                        <th className="text-right py-1 px-2">Conf.</th>
                      </tr></thead>
                      <tbody>
                        {entities.map((e, i) => (
                          <tr key={i} onClick={() => handleEntityClick(e.id)}
                            className={`border-b border-slate-800 cursor-pointer hover:bg-slate-800 ${selectedEntity === e.id ? "bg-blue-900/30" : ""}`}>
                            <td className="py-1 px-2"><span className={`px-1.5 py-0.5 rounded text-[10px] ${ENTITY_COLORS[e.entity_type] || "bg-slate-700"}`}>{e.entity_type}</span></td>
                            <td className="py-1 px-2 text-slate-300">{e.entity_text}</td>
                            <td className="py-1 px-2 text-slate-500">{e.extraction_method}</td>
                            <td className="py-1 px-2"><span className={`px-1.5 py-0.5 rounded text-[10px] ${REVIEW_BADGES[e.review_status] || "bg-slate-700"}`}>{e.review_status}</span></td>
                            <td className="text-right py-1 px-2 text-slate-500">{e.confidence?.toFixed(2) ?? "-"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}

              {/* Entity detail + review modal */}
              {selectedEntity && entityDetail && (
                <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50 p-4" onClick={() => setSelectedEntity(null)}>
                  <div className="bg-slate-900 rounded-lg border border-slate-700 max-w-2xl w-full max-h-[80vh] overflow-y-auto p-6" onClick={ev => ev.stopPropagation()}>
                    <div className="flex justify-between items-start mb-4">
                      <h3 className="text-lg font-semibold text-white">Entity Detail & Review</h3>
                      <button onClick={() => setSelectedEntity(null)} className="text-slate-500 hover:text-white"><X className="w-5 h-5" /></button>
                    </div>

                    {/* Entity info */}
                    <div className="space-y-2 text-sm">
                      <div className="flex justify-between"><span className="text-slate-500">Type:</span>
                        <span className={`px-2 py-0.5 rounded text-xs ${ENTITY_COLORS[entityDetail.entity_type] || "bg-slate-700"}`}>{entityDetail.entity_type}</span></div>
                      <div className="flex justify-between"><span className="text-slate-500">Text:</span><span className="text-slate-300">{entityDetail.entity_text}</span></div>
                      <div className="flex justify-between"><span className="text-slate-500">Method:</span><span className="text-slate-300">{entityDetail.extraction_method}</span></div>
                      <div className="flex justify-between"><span className="text-slate-500">Review:</span>
                        <span className={`px-2 py-0.5 rounded text-xs ${REVIEW_BADGES[entityDetail.review_status] || "bg-slate-700"}`}>{entityDetail.review_status}</span></div>
                      <div className="flex justify-between"><span className="text-slate-500">Confidence:</span><span className="text-slate-300">{entityDetail.confidence?.toFixed(3) ?? "N/A"}</span></div>
                    </div>

                    {/* Source evidence */}
                    {entityDetail.source_evidence && (
                      <div className="mt-4">
                        <p className="text-xs text-slate-500 mb-1">Source Evidence:</p>
                        <div className="bg-slate-800 rounded p-2 text-xs text-slate-400 italic">"{entityDetail.source_evidence}"</div>
                      </div>
                    )}

                    {/* Original text record */}
                    {entityDetail.text_record && (
                      <div className="mt-3">
                        <p className="text-xs text-slate-500 mb-1">Source Text Record:</p>
                        <div className="bg-slate-800 rounded p-2 text-xs text-slate-400">{entityDetail.text_record.text_content?.slice(0, 300)}...</div>
                        <p className="text-xs text-slate-600 mt-1">Record: {entityDetail.text_record.source_record_id} · Machine: {entityDetail.text_record.machine_id ?? "N/A"}</p>
                      </div>
                    )}

                    {/* Relationships */}
                    {entityDetail.relationships?.length > 0 && (
                      <div className="mt-3">
                        <p className="text-xs text-slate-500 mb-1">Relationships ({entityDetail.relationships.length}):</p>
                        {entityDetail.relationships.map((r: any, i: number) => (
                          <div key={i} className="text-xs text-slate-400 bg-slate-800 rounded p-1.5 mb-1">
                            {r.relation_type} → {r.target_entity_id === selectedEntity ? "this entity" : r.source_entity_id === selectedEntity ? "this entity" : "other"}
                            {r.evidence && <span className="text-slate-600"> | {r.evidence.slice(0, 80)}</span>}
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Review actions */}
                    <div className="mt-4 pt-4 border-t border-slate-800">
                      <h4 className="text-sm font-semibold text-slate-300 mb-2">Review Actions</h4>
                      {!reviewAction ? (
                        <div className="flex gap-2">
                          <Button variant="secondary" onClick={() => setReviewAction("confirm")}><CheckCircle2 className="w-4 h-4 inline mr-1" /> Confirm</Button>
                          <Button variant="secondary" onClick={() => setReviewAction("correct")}><Edit3 className="w-4 h-4 inline mr-1" /> Correct</Button>
                          <Button variant="secondary" onClick={() => handleReview("reject")}><XCircle className="w-4 h-4 inline mr-1" /> Reject</Button>
                        </div>
                      ) : reviewAction === "correct" ? (
                        <div className="space-y-2">
                          <div>
                            <label className="text-xs text-slate-400 block mb-1">Corrected Type</label>
                            <select value={correctedType} onChange={e => setCorrectedType(e.target.value)}
                              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-2 py-1 text-sm text-slate-200">
                              <option value="">Keep original</option>
                              <option value="machine">machine</option>
                              <option value="component">component</option>
                              <option value="fault">fault</option>
                              <option value="symptom">symptom</option>
                              <option value="failure_mode">failure_mode</option>
                              <option value="maintenance_action">maintenance_action</option>
                              <option value="possible_cause">possible_cause</option>
                            </select>
                          </div>
                          <div>
                            <label className="text-xs text-slate-400 block mb-1">Corrected Text</label>
                            <input value={correctedText} onChange={e => setCorrectedText(e.target.value)} placeholder="Keep original"
                              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-2 py-1 text-sm text-slate-200" />
                          </div>
                          <div className="flex gap-2">
                            <Button onClick={() => handleReview("correct")}>Save Correction</Button>
                            <Button variant="secondary" onClick={() => setReviewAction(null)}>Cancel</Button>
                          </div>
                        </div>
                      ) : null}

                      {/* Annotation history */}
                      {entityDetail.annotations?.length > 0 && (
                        <div className="mt-3">
                          <p className="text-xs text-slate-500 mb-1">Annotation History:</p>
                          {entityDetail.annotations.map((a: any, i: number) => (
                            <div key={i} className="text-xs text-slate-500">
                              {a.created_at?.slice(0, 19)}: {a.action}
                              {a.corrected_entity_type && ` → ${a.corrected_entity_type}`}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* --- Summary tab --- */}
          {tab === "summary" && (
            <div className="space-y-4">
              {summary ? (
                <>
                  <Card>
                    <h3 className="text-sm font-semibold text-slate-300 mb-3">Extraction Summary</h3>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                      <div><span className="text-slate-500">Total Entities:</span> {summary.total_entities}</div>
                      <div><span className="text-slate-500">Total Relations:</span> {summary.total_relations}</div>
                      <div><span className="text-slate-500">Classified:</span> {summary.total_classified}</div>
                    </div>
                  </Card>

                  {summary.by_type && Object.keys(summary.by_type).length > 0 && (
                    <Card>
                      <h3 className="text-sm font-semibold text-slate-300 mb-3">Entities by Type</h3>
                      <div className="space-y-1">
                        {Object.entries(summary.by_type).sort((a: any, b: any) => b[1] - a[1]).map(([type, count]: [string, any]) => (
                          <div key={type} className="flex items-center gap-2 text-sm">
                            <span className={`px-2 py-0.5 rounded text-xs ${ENTITY_COLORS[type] || "bg-slate-700"}`}>{type}</span>
                            <span className="text-slate-400">{count}</span>
                          </div>
                        ))}
                      </div>
                    </Card>
                  )}

                  {summary.by_review_status && Object.keys(summary.by_review_status).length > 0 && (
                    <Card>
                      <h3 className="text-sm font-semibold text-slate-300 mb-3">Review Status</h3>
                      <div className="space-y-1">
                        {Object.entries(summary.by_review_status).map(([status, count]: [string, any]) => (
                          <div key={status} className="flex items-center gap-2 text-sm">
                            <span className={`px-2 py-0.5 rounded text-xs ${REVIEW_BADGES[status] || "bg-slate-700"}`}>{status}</span>
                            <span className="text-slate-400">{count}</span>
                          </div>
                        ))}
                      </div>
                    </Card>
                  )}

                  {summary.by_method && Object.keys(summary.by_method).length > 0 && (
                    <Card>
                      <h3 className="text-sm font-semibold text-slate-300 mb-3">Extraction Methods</h3>
                      <div className="space-y-1">
                        {Object.entries(summary.by_method).map(([method, count]: [string, any]) => (
                          <div key={method} className="text-sm text-slate-400">{method}: {count}</div>
                        ))}
                      </div>
                    </Card>
                  )}
                </>
              ) : (
                <Card><p className="text-sm text-slate-500">No summary data. Run text analysis first.</p></Card>
              )}
            </div>
          )}

          {/* --- Search tab --- */}
          {tab === "search" && (
            <div className="space-y-4">
              <Card>
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Semantic Search</h3>
                <div className="flex gap-2">
                  <input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search maintenance text..."
                    className="flex-1 bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
                    onKeyDown={e => e.key === "Enter" && handleSearch()} />
                  <Button variant="secondary" onClick={handleSearch}><Search className="w-4 h-4 inline mr-1" /> Search</Button>
                </div>
              </Card>

              {searchResults.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Search Results ({searchResults.length})</h3>
                  <div className="space-y-2">
                    {searchResults.map((r, i) => (
                      <div key={i} className="bg-slate-900 rounded-lg p-3 border border-slate-800">
                        <p className="text-sm text-slate-300">{r.text}</p>
                        <p className="text-xs text-slate-500 mt-1">Score: {r.score} · Record: {r.source_record_id}{r.machine_id ? ` · Machine: ${r.machine_id}` : ""}</p>
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </div>
          )}

          {/* --- Experiments tab --- */}
          {tab === "experiments" && (
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">Experiment History</h3>
              {experiments.length === 0 ? (
                <p className="text-sm text-slate-500">No experiments yet. Run text analysis to see results here.</p>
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
                            {e.metrics?.n_entities !== undefined ? `Entities: ${e.metrics.n_entities}` : "-"}
                            {e.metrics?.n_relations !== undefined ? `, Relations: ${e.metrics.n_relations}` : ""}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          )}
        </div>
      )}
      <ArchitectureButton modelName="all-MiniLM-L6-v2" />
    </div>
  );
}
