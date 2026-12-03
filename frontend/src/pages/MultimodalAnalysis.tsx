/** Multimodal Analysis page — Phase 7: evidence matching, fusion, provenance. */

import { useState, useEffect, useCallback } from "react";
import { Layers, Play, Loader2, ChevronRight, AlertTriangle, CheckCircle2, X, Info } from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { getStub, postStub } from "@/services/api";
import { ArchitectureButton } from "@/components/graph/ArchitectureButton";

type Tab = "evidence" | "match" | "fuse" | "results";

const AGREEMENT_COLORS: Record<string, string> = {
  agreeing: "text-green-400",
  disagreeing: "text-red-400",
  partial: "text-amber-400",
  single_modality: "text-slate-400",
};

export default function MultimodalAnalysis() {
  const [tab, setTab] = useState<Tab>("evidence");

  // Evidence discovery
  const [evidence, setEvidence] = useState<any>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(false);

  // Matching
  const [matchConfig, setMatchConfig] = useState({
    image_analysis_id: "",
    sensor_analysis_id: "",
    text_analysis_id: "",
    matching_strategy: "auto",
    timestamp_window_minutes: 30,
  });
  const [matching, setMatching] = useState(false);
  const [matchRunId, setMatchRunId] = useState("");
  const [matchReport, setMatchReport] = useState<any>(null);

  // Fusion
  const [fusionConfig, setFusionConfig] = useState({ fusion_strategy: "evidence_level" });
  const [fusing, setFusing] = useState(false);
  const [fusionRunId, setFusionRunId] = useState("");
  const [fusionResults, setFusionResults] = useState<any>(null);

  // Fusion runs list
  const [fusionRuns, setFusionRuns] = useState<any[]>([]);

  // Error
  const [error, setError] = useState("");

  useEffect(() => {
    loadEvidence();
    loadFusionRuns();
  }, []);

  const loadEvidence = async () => {
    setLoadingEvidence(true);
    try {
      const res: any = await getStub("/fusion/available-evidence");
      setEvidence(res?.data);
    } catch { setEvidence(null); }
    finally { setLoadingEvidence(false); }
  };

  const loadFusionRuns = async () => {
    try {
      const res: any = await getStub("/fusion/runs");
      setFusionRuns(res?.data ?? []);
    } catch { setFusionRuns([]); }
  };

  const handleMatch = async () => {
    setMatching(true); setError(""); setMatchReport(null);
    try {
      const res: any = await postStub("/fusion/match", {
        image_analysis_id: matchConfig.image_analysis_id || undefined,
        sensor_analysis_id: matchConfig.sensor_analysis_id || undefined,
        text_analysis_id: matchConfig.text_analysis_id || undefined,
        matching_strategy: matchConfig.matching_strategy,
        timestamp_window_minutes: matchConfig.timestamp_window_minutes,
      });
      setMatchRunId(res?.data?.matching_run_id ?? "");
      if (res?.data?.matching_run_id) {
        const report: any = await getStub(`/fusion/match/${res.data.matching_run_id}/report`);
        setMatchReport(report?.data);
      }
    } catch (e: any) { setError(e?.error?.message || "Matching failed"); }
    finally { setMatching(false); }
  };

  const handleFuse = async () => {
    if (!matchRunId) { setError("Run matching first"); return; }
    setFusing(true); setError("");
    try {
      const res: any = await postStub("/fusion/run", {
        matching_run_id: matchRunId,
        fusion_strategy: fusionConfig.fusion_strategy,
      });
      const frunId = res?.data?.fusion_run_id;
      setFusionRunId(frunId ?? "");
      if (frunId) {
        const detail: any = await getStub(`/fusion/runs/${frunId}`);
        setFusionResults(detail?.data);
        loadFusionRuns();
      }
    } catch (e: any) { setError(e?.error?.message || "Fusion failed"); }
    finally { setFusing(false); }
  };

  const noEvidence = !evidence || (
    evidence.image?.total_records === 0 &&
    evidence.sensor?.total_records === 0 &&
    evidence.text?.total_records === 0
  );

  return (
    <div>
      <PageHeader
        title="Multimodal Analysis"
        description="Match image, sensor, and text evidence across modalities using verified identifiers, then apply evidence-level or decision-level fusion."
      />

      {/* Tab bar */}
      <div className="flex gap-2 border-b border-slate-700 pb-1 mb-4 flex-wrap">
        {([
          { key: "evidence", label: "Available Evidence" },
          { key: "match", label: "Match Records" },
          { key: "fuse", label: "Fuse Evidence" },
          { key: "results", label: "Fusion Results" },
        ] as { key: Tab; label: string }[]).map(t => (
          <button key={t.key} onClick={() => setTab(t.key)}
            className={`px-3 py-1.5 text-sm rounded-t transition-colors ${tab === t.key ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"}`}>
            {t.label}
          </button>
        ))}
      </div>

      {error && (
        <Card className="border-red-700 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </Card>
      )}

      {/* --- Evidence tab --- */}
      {tab === "evidence" && (
        <div className="space-y-4">
          <Card>
            <div className="flex justify-end mb-3">
              <ArchitectureButton modelName="multimodal_fusion" />
            </div>

            <div className="flex justify-between items-center mb-3">
              <h3 className="text-sm font-semibold text-slate-300">Evidence Available Across Modalities</h3>
              <Button variant="secondary" onClick={loadEvidence} disabled={loadingEvidence}>
                {loadingEvidence ? <Loader2 className="w-4 h-4 animate-spin" /> : "Refresh"}
              </Button>
            </div>

            {noEvidence ? (
              <EmptyState icon={<Layers className="w-8 h-8" />} title="No Analysis Results Yet"
                message="Run image anomaly detection, sensor analysis, and text analysis first to generate evidence for fusion." />
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {["image", "sensor", "text"].map(mod => {
                  const ev = evidence?.[mod];
                  if (!ev) return null;
                  return (
                    <div key={mod} className="bg-slate-800 rounded-lg p-3">
                      <h4 className="text-sm font-semibold text-slate-200 capitalize mb-2">{mod}</h4>
                      <div className="space-y-1 text-xs text-slate-400">
                        <div>Records: <span className="text-white">{ev.total_records}</span></div>
                        <div>With Machine ID: <span className={ev.with_machine_id > 0 ? "text-green-400" : "text-slate-500"}>{ev.with_machine_id}</span></div>
                        <div>With Inspection ID: <span className={ev.with_inspection_id > 0 ? "text-green-400" : "text-slate-500"}>{ev.with_inspection_id}</span></div>
                        <div>With Timestamp: <span className={ev.with_timestamp > 0 ? "text-green-400" : "text-slate-500"}>{ev.with_timestamp}</span></div>
                        <div className="pt-1 space-y-0.5">
                          <div className={`${ev.can_match_by_inspection_id ? "text-green-400" : "text-red-400"}`}>
                            {ev.can_match_by_inspection_id ? "✓" : "✗"} Exact ID matching
                          </div>
                          <div className={`${ev.can_match_by_machine_timestamp ? "text-green-400" : "text-red-400"}`}>
                            {ev.can_match_by_machine_timestamp ? "✓" : "✗"} Machine+timestamp matching
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {evidence?.analysis_runs && (
              <div className="mt-4">
                <p className="text-xs text-slate-500 mb-2">Completed Analysis Runs:</p>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  {["image", "sensor", "text"].map(mod => (
                    <div key={mod}>
                      <p className="text-xs text-slate-400 capitalize mb-1">{mod}</p>
                      {(evidence.analysis_runs[mod] ?? []).map((r: any) => (
                        <div key={r.id} className="text-xs text-slate-500 bg-slate-800 rounded px-2 py-1 mb-0.5 font-mono">
                          {r.id.slice(0, 8)}... {r.model_name} {r.created_at?.slice(0, 10)}
                        </div>
                      ))}
                      {(evidence.analysis_runs[mod] ?? []).length === 0 && (
                        <p className="text-xs text-slate-600 italic">No completed runs</p>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </Card>

          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-2">Matching Strategy Guide</h3>
            <div className="space-y-2 text-xs text-slate-400">
              <div className="flex gap-2">
                <span className="text-green-400 font-mono">exact_id</span>
                <span>Use when datasets share inspection_id or machine_id. Strictest — no timestamp fallback.</span>
              </div>
              <div className="flex gap-2">
                <span className="text-amber-400 font-mono">machine_timestamp</span>
                <span>Use when records share machine_id and have timestamps. Proximity is flagged as ambiguous — does not prove same event.</span>
              </div>
              <div className="flex gap-2">
                <span className="text-blue-400 font-mono">explicit</span>
                <span>Use user-defined ID mappings only. Configure mappings via API POST /api/fusion/mappings.</span>
              </div>
              <div className="flex gap-2">
                <span className="text-slate-300 font-mono">auto</span>
                <span>Tries exact_id first; falls back to machine_timestamp if no exact matches found.</span>
              </div>
            </div>
            <div className="mt-3 p-2 bg-slate-800 rounded text-xs text-amber-300 flex gap-2">
              <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" />
              <span>Records are NEVER matched by row order or file name. Timestamp proximity is flagged as ambiguous and does not confirm shared identity.</span>
            </div>
          </Card>
        </div>
      )}

      {/* --- Match tab --- */}
      {tab === "match" && (
        <div className="space-y-4">
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-3">Matching Configuration</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Matching Strategy</label>
                <select value={matchConfig.matching_strategy} onChange={e => setMatchConfig({ ...matchConfig, matching_strategy: e.target.value })}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                  <option value="auto">auto (try exact_id, then machine_timestamp)</option>
                  <option value="exact_id">exact_id (shared inspection_id / machine_id)</option>
                  <option value="machine_timestamp">machine_timestamp (machine_id + timestamp proximity)</option>
                  <option value="explicit">explicit (user-defined mappings only)</option>
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Timestamp Window (minutes)</label>
                <input type="number" value={matchConfig.timestamp_window_minutes} onChange={e => setMatchConfig({ ...matchConfig, timestamp_window_minutes: parseInt(e.target.value) || 30 })}
                  className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200" />
                <p className="text-xs text-slate-600 mt-1">Only used for machine_timestamp strategy. Proximity ≠ confirmed identity.</p>
              </div>
            </div>
            <div className="mt-4">
              <Button onClick={handleMatch} disabled={matching}>
                {matching ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Matching...</> : <><Play className="w-4 h-4 inline mr-1" /> Run Matching</>}
              </Button>
            </div>
          </Card>

          {matchReport && (
            <div className="space-y-3">
              {/* Summary */}
              <Card>
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Matching Report</h3>
                <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-sm">
                  <div><span className="text-slate-500">Strategy:</span> <span className="text-blue-400">{matchReport.strategy}</span></div>
                  <div><span className="text-slate-500">Matched groups:</span> <span className="text-green-400">{matchReport.total_matched_groups}</span></div>
                  <div><span className="text-slate-500">Ambiguous:</span> <span className="text-amber-400">{matchReport.total_ambiguous}</span></div>
                  <div><span className="text-slate-500">Unmatched:</span> {matchReport.total_unmatched_image + matchReport.total_unmatched_sensor + matchReport.total_unmatched_text}</div>
                </div>
                {matchReport.data_quality_warnings?.length > 0 && (
                  <div className="mt-3 space-y-1">
                    {matchReport.data_quality_warnings.map((w: string, i: number) => (
                      <div key={i} className="flex gap-2 text-xs text-amber-300">
                        <AlertTriangle className="w-3 h-3 flex-shrink-0 mt-0.5" /> {w}
                      </div>
                    ))}
                  </div>
                )}
              </Card>

              {/* Matched groups */}
              {matchReport.matched_groups?.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Matched Groups ({matchReport.matched_groups.length})</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead><tr className="text-slate-400 border-b border-slate-700">
                        <th className="text-left py-1 px-2">Group</th>
                        <th className="text-left py-1 px-2">Machine</th>
                        <th className="text-left py-1 px-2">Method</th>
                        <th className="text-center py-1 px-2">Img</th>
                        <th className="text-center py-1 px-2">Sen</th>
                        <th className="text-center py-1 px-2">Txt</th>
                        <th className="text-left py-1 px-2">Missing</th>
                        <th className="text-left py-1 px-2">Status</th>
                      </tr></thead>
                      <tbody>
                        {matchReport.matched_groups.slice(0, 50).map((g: any, i: number) => (
                          <tr key={i} className="border-b border-slate-800 text-slate-300">
                            <td className="py-1 px-2 font-mono text-slate-500">{g.group_key?.slice(0, 16)}</td>
                            <td className="py-1 px-2">{g.machine_id ?? "-"}</td>
                            <td className="py-1 px-2 text-slate-500">{g.matching_method}</td>
                            <td className="text-center py-1 px-2">{g.has_image ? "✓" : "—"}</td>
                            <td className="text-center py-1 px-2">{g.has_sensor ? "✓" : "—"}</td>
                            <td className="text-center py-1 px-2">{g.has_text ? "✓" : "—"}</td>
                            <td className="py-1 px-2 text-amber-400">{g.missing_modalities?.join(", ") || "—"}</td>
                            <td className="py-1 px-2">
                              {g.is_ambiguous && <span className="text-amber-400 text-[10px]">ambiguous</span>}
                              {g.conflict_note && <span className="text-red-400 text-[10px]" title={g.conflict_note}>conflict</span>}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}

              {/* Unmatched */}
              {matchReport.unmatched_records?.length > 0 && (
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-2">Unmatched Records ({matchReport.unmatched_records.length})</h3>
                  <div className="space-y-1">
                    {matchReport.unmatched_records.slice(0, 20).map((r: any, i: number) => (
                      <div key={i} className="text-xs text-slate-500">
                        <span className="text-amber-400">{r.modality}</span> · {r.source_record_id?.slice(0, 16)} · {r.reason}
                      </div>
                    ))}
                  </div>
                </Card>
              )}
            </div>
          )}
        </div>
      )}

      {/* --- Fuse tab --- */}
      {tab === "fuse" && (
        <div className="space-y-4">
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-3">Fusion Configuration</h3>
            {!matchRunId && (
              <div className="p-3 bg-amber-900/30 border border-amber-700 rounded-lg text-sm text-amber-300 mb-3">
                Run the Match tab first to generate a matching run, then configure fusion here.
              </div>
            )}
            <div className="mb-3 text-xs text-slate-500">Matching run and fusion run IDs are managed automatically.</div>
            <div className="mb-3">
              <label className="text-xs text-slate-400 block mb-1">Fusion Strategy</label>
              <select value={fusionConfig.fusion_strategy} onChange={e => setFusionConfig({ ...fusionConfig, fusion_strategy: e.target.value })}
                className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200">
                <option value="evidence_level">Evidence-Level (always available, no model training)</option>
                <option value="late_decision">Late Decision (combines existing model outputs)</option>
                <option value="early_feature">Early Feature (concatenates feature vectors)</option>
              </select>
            </div>
            <div className="p-3 bg-slate-800 rounded-lg text-xs text-slate-400 mb-3">
              <Info className="w-3 h-3 inline mr-1" />
              None of these strategies train a new multimodal model. Combined assessments are
              descriptive summaries — not probabilities or confirmed failure diagnoses.
            </div>
            <Button onClick={handleFuse} disabled={fusing || !matchRunId}>
              {fusing ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Running...</> : <><Play className="w-4 h-4 inline mr-1" /> Run Fusion</>}
            </Button>
          </Card>

          {fusionResults && (
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">
                Fusion Complete — {fusionResults.n_fusion_results} Results
              </h3>
              <p className="text-xs text-slate-500 mb-2">{fusionResults.strategy_description}</p>
              <div className="space-y-2">
                {(fusionResults.results ?? []).slice(0, 20).map((r: any, i: number) => (
                  <div key={i} className="bg-slate-900 rounded-lg p-3 border border-slate-800">
                    <div className="flex justify-between items-start">
                      <div>
                        <span className="text-sm font-medium text-white">{r.machine_id ?? "Unknown Machine"}</span>
                        {r.inspection_id && <span className="text-xs text-slate-500 ml-2">Insp: {r.inspection_id}</span>}
                      </div>
                      <span className={`text-xs font-medium ${AGREEMENT_COLORS[r.agreement_status] || "text-slate-400"}`}>
                        {r.agreement_status}
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1">{r.combined_assessment}</p>
                    {r.missing_modalities?.length > 0 && (
                      <p className="text-xs text-amber-400 mt-1">Missing: {r.missing_modalities.join(", ")}</p>
                    )}
                    {r.uncertainty_note && (
                      <p className="text-xs text-slate-500 mt-1 italic">{r.uncertainty_note}</p>
                    )}
                    {r.limitation_note && (
                      <p className="text-xs text-slate-600 mt-1">{r.limitation_note}</p>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>
      )}

      {/* --- Results tab --- */}
      {tab === "results" && (
        <div className="space-y-4">
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-3">Fusion Run History</h3>
            {fusionRuns.length === 0 ? (
              <p className="text-sm text-slate-500">No fusion runs yet. Run matching and fusion first.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead><tr className="text-slate-400 border-b border-slate-700">
                    <th className="text-left py-2 px-2">Run ID</th>
                    <th className="text-left py-2 px-2">Strategy</th>
                    <th className="text-left py-2 px-2">Status</th>
                    <th className="text-right py-2 px-2">Results</th>
                    <th className="text-left py-2 px-2">Created</th>
                  </tr></thead>
                  <tbody>
                    {fusionRuns.map((r, i) => (
                      <tr key={i} className="border-b border-slate-800 text-slate-300 cursor-pointer hover:bg-slate-800"
                        onClick={async () => {
                          const detail: any = await getStub(`/fusion/runs/${r.id}`);
                          setFusionResults(detail?.data);
                          setFusionRunId(r.id);
                          setTab("fuse");
                        }}>
                        <td className="py-2 px-2 font-mono text-xs text-slate-500">{r.id.slice(0, 8)}...</td>
                        <td className="py-2 px-2">{r.fusion_strategy}</td>
                        <td className="py-2 px-2">
                          <span className={`px-2 py-0.5 rounded text-xs ${r.status === "completed" ? "bg-green-900 text-green-300" : "bg-red-900 text-red-300"}`}>{r.status}</span>
                        </td>
                        <td className="py-2 px-2 text-right">{r.n_fusion_results}</td>
                        <td className="py-2 px-2 text-xs text-slate-500">{r.created_at?.slice(0, 19)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  );
}
