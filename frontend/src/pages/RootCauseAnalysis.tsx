/**
 * Root-Cause Analysis — Phase 9
 *
 * Tabs:
 *   1. Rank Candidates — run exploratory or GNN analysis, view ranked candidates
 *   2. GNN Training   — configure and launch supervised GNN training
 *   3. Experiments    — view training history and metrics
 *
 * Scientific disclaimers are displayed at every step:
 *   - Candidates are hypothetical, not confirmed root causes
 *   - Exploratory scores are heuristic, not learned
 *   - Supervised training requires labelled nodes (root_cause_label mapping)
 */

import { useState, useEffect } from "react";
import {
  GitBranch, Play, Loader2, CheckCircle2, AlertTriangle,
  ChevronDown, ChevronRight, Info, FlaskConical, History, Zap, Network,
} from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import {
  rankRootCauses,
  getRootCauseCandidates,
  confirmRootCause,
  trainGnn,
  listGnnExperiments,
  getGnnGraphSummary,
  listGnnModels,
} from "@/services/api";
import type {
  RootCauseCandidate,
  GnnGraphSummary,
  GnnExperiment,
  GnnTrainingResult,
  GraphData,
} from "@/types";
import { getStub } from "@/services/api";
import { CytoscapeGraph } from "@/components/graph/CytoscapeGraph";
import { ArchitectureButton } from "@/components/graph/ArchitectureButton";
import { useWorkflow } from "@/hooks/useWorkflow";
import { useAppStore } from "@/stores/appStore";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TABS = [
  { id: "rank", label: "Rank Candidates", icon: GitBranch },
  { id: "train", label: "GNN Training", icon: FlaskConical },
  { id: "experiments", label: "Experiments", icon: History },
];

const MODEL_OPTIONS = [
  { value: "exploratory", label: "Exploratory Baseline (heuristic — no labels needed)" },
  { value: "gcn", label: "GCN — Graph Convolutional Network (supervised)" },
  { value: "graphsage", label: "GraphSAGE (supervised, inductive)" },
  { value: "gat", label: "GAT — Graph Attention Network (supervised)" },
];

const DISCLAIMER =
  "This result is a model-generated root-cause hypothesis and requires engineering verification.";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function SupervisionBadge({ type }: { type: string }) {
  const isExploratory = type === "exploratory";
  return (
    <span
      className={`px-2 py-0.5 rounded text-xs font-medium ${
        isExploratory ? "bg-amber-900/60 text-amber-300" : "bg-blue-900/60 text-blue-300"
      }`}
    >
      {isExploratory ? "exploratory" : "trained"}
    </span>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    hypothetical: "bg-yellow-900/60 text-yellow-300 border border-yellow-700",
    confirmed: "bg-green-900/60 text-green-300 border border-green-700",
    inferred: "bg-amber-900/40 text-amber-400",
    verified: "bg-blue-900/40 text-blue-300",
  };
  return (
    <span className={`px-2 py-0.5 rounded text-xs ${styles[status] || "bg-slate-700 text-slate-300"}`}>
      {status}
    </span>
  );
}

function DisclaimerBanner() {
  return (
    <div className="flex items-start gap-2 bg-amber-950/40 border border-amber-800/50 rounded-lg px-3 py-2 text-xs text-amber-300">
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
      <span>{DISCLAIMER}</span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Evidence Path display
// ---------------------------------------------------------------------------

function EvidencePaths({ paths }: { paths: string[][] }) {
  const [open, setOpen] = useState(false);
  if (!paths || paths.length === 0) return null;
  return (
    <div className="mt-2">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1 text-xs text-slate-500 hover:text-slate-300 transition-colors"
      >
        {open ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
        {paths.length} evidence path{paths.length > 1 ? "s" : ""}
      </button>
      {open && (
        <div className="mt-1 space-y-1">
          {paths.map((path, i) => (
            <div key={i} className="flex items-center flex-wrap gap-1">
              {path.map((step, j) => (
                <span key={j} className="flex items-center gap-1">
                  <span className="bg-slate-700 text-slate-300 text-xs px-1.5 py-0.5 rounded">
                    {step}
                  </span>
                  {j < path.length - 1 && (
                    <span className="text-slate-600 text-xs">→</span>
                  )}
                </span>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Candidate card
// ---------------------------------------------------------------------------

function CandidateCard({
  candidate,
  onConfirm,
}: {
  candidate: RootCauseCandidate;
  onConfirm: (id: string, evidence: string) => Promise<void>;
}) {
  const [confirming, setConfirming] = useState(false);
  const [evidenceText, setEvidenceText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async () => {
    if (!evidenceText.trim()) return;
    setSubmitting(true);
    setError("");
    try {
      await onConfirm(candidate.id, evidenceText);
      setConfirming(false);
      setEvidenceText("");
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Confirmation failed");
    } finally {
      setSubmitting(false);
    }
  };

  const isConfirmed = candidate.verification_status === "confirmed";

  return (
    <Card>
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          {/* Header row */}
          <div className="flex items-center flex-wrap gap-2 mb-1">
            <span className="text-lg font-bold text-amber-400 shrink-0">#{candidate.rank}</span>
            <span className="text-sm text-white font-medium truncate">
              {candidate.candidate_description}
            </span>
            <SupervisionBadge type={candidate.supervision_type} />
            <StatusBadge status={candidate.verification_status} />
            {isConfirmed && (
              <span className="flex items-center gap-1 text-xs text-green-400">
                <CheckCircle2 className="w-3 h-3" /> Confirmed
              </span>
            )}
          </div>

          {/* Metadata row */}
          <div className="flex flex-wrap gap-3 text-xs text-slate-400 ml-7">
            <span>Score: <span className="text-slate-300 font-mono">{candidate.score?.toFixed(4)}</span></span>
            <span>Model: <span className="text-slate-300">{candidate.model_name}</span></span>
            {candidate.machine_id && (
              <span>Machine: <span className="text-slate-300">{candidate.machine_id}</span></span>
            )}
            {candidate.supporting_nodes.length > 0 && (
              <span>{candidate.supporting_nodes.length} supporting node{candidate.supporting_nodes.length > 1 ? "s" : ""}</span>
            )}
          </div>

          {/* Supporting nodes */}
          {candidate.supporting_nodes.length > 0 && (
            <div className="ml-7 mt-1.5 flex flex-wrap gap-1">
              {candidate.supporting_nodes.map((n, i) => (
                <span key={i} className="text-xs bg-slate-800 text-slate-400 px-1.5 py-0.5 rounded">
                  {n}
                </span>
              ))}
            </div>
          )}

          {/* Evidence paths */}
          <div className="ml-7">
            <EvidencePaths paths={candidate.evidence_paths} />
          </div>

          {/* Evidence text */}
          {candidate.evidence && (
            <p className="ml-7 mt-1.5 text-xs text-slate-500 leading-relaxed line-clamp-2">
              {candidate.evidence}
            </p>
          )}
        </div>

        {/* Confirm button */}
        {!isConfirmed && (
          <Button
            variant="secondary"
            onClick={() => { setConfirming(true); setEvidenceText(""); setError(""); }}
            className="shrink-0 text-xs"
          >
            Confirm
          </Button>
        )}
      </div>

      {/* Confirmation form */}
      {confirming && (
        <div className="mt-3 pt-3 border-t border-slate-800">
          <p className="text-xs text-amber-400 mb-2 flex items-center gap-1">
            <Info className="w-3 h-3" />
            Confirmation requires physical or maintenance evidence. Only confirm when independently established.
          </p>
          <label className="text-xs text-slate-400 block mb-1">
            Confirmation Evidence <span className="text-red-400">*</span>
          </label>
          <textarea
            value={evidenceText}
            onChange={(e) => setEvidenceText(e.target.value)}
            placeholder="Describe the physical or maintenance evidence that independently confirms this root cause (e.g., 'Bearing replaced, vibration anomaly resolved — maintenance log 2026-11-12')..."
            className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 h-20 resize-none focus:outline-none focus:border-amber-600"
          />
          {error && <p className="text-xs text-red-400 mt-1">{error}</p>}
          <div className="flex gap-2 mt-2">
            <Button onClick={handleSubmit} disabled={!evidenceText.trim() || submitting}>
              {submitting ? <><Loader2 className="w-3 h-3 inline mr-1 animate-spin" /> Saving...</> : "Submit Confirmation"}
            </Button>
            <Button variant="secondary" onClick={() => setConfirming(false)}>Cancel</Button>
          </div>
        </div>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Tab: Rank Candidates
// ---------------------------------------------------------------------------

function RankTab() {
  const [analysisId, setAnalysisId] = useState("");
  const [modelName, setModelName] = useState("exploratory");
  const [topK, setTopK] = useState(10);
  const [running, setRunning] = useState(false);
  const [candidates, setCandidates] = useState<RootCauseCandidate[]>([]);
  const [rankingResult, setRankingResult] = useState<{
    n_candidates: number; model_name: string; supervision_type: string;
    warnings: string[]; disclaimer: string;
  } | null>(null);
  const [error, setError] = useState("");
  const [graphSummary, setGraphSummary] = useState<GnnGraphSummary | null>(null);
  const [sourceGraph, setSourceGraph] = useState<GraphData | null>(null);

  useEffect(() => {
    const cached = useAppStore.getState().getPageCache("root-cause");
    if (cached) {
      if (cached.candidates) setCandidates(cached.candidates);
      if (cached.rankingResult) setRankingResult(cached.rankingResult);
      if (cached.analysisId) setAnalysisId(cached.analysisId);
      if (cached.graphSummary) setGraphSummary(cached.graphSummary);
      if (cached.sourceGraph) setSourceGraph(cached.sourceGraph);
    }
  }, []);

  useEffect(() => {
    useAppStore.getState().setPageCache("root-cause", {
      candidates, rankingResult, analysisId, graphSummary, sourceGraph,
    });
  }, [candidates, rankingResult, analysisId, graphSummary, sourceGraph]);

  const loadGraphSummary = async () => {
    if (!analysisId.trim()) return;
    try {
      const [summaryRes, graphRes] = await Promise.all([
        getGnnGraphSummary(analysisId.trim()),
        getStub(`/graph/${analysisId.trim()}`),
      ]);
      if (summaryRes.status === "ok" && summaryRes.data) setGraphSummary(summaryRes.data);
      if (graphRes.status === "ok" && graphRes.data) setSourceGraph(graphRes.data as GraphData);
    } catch {
      /* ignore */
    }
  };

  const handleRank = async () => {
    if (!analysisId.trim()) return;
    setRunning(true);
    setError("");
    setCandidates([]);
    setRankingResult(null);
    try {
      const res = await rankRootCauses(analysisId.trim(), modelName, topK);
      if (res.status === "ok" && res.data) {
        setRankingResult(res.data);
        // Reload from DB to get persisted IDs
        const detail = await getRootCauseCandidates(analysisId.trim());
        if (detail.status === "ok" && detail.data) {
          setCandidates(detail.data.candidates ?? []);
        }
      } else {
        setError("Ranking failed — check the analysis ID.");
      }
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Ranking failed");
    } finally {
      setRunning(false);
    }
  };

  const handleConfirm = async (candidateId: string, evidence: string) => {
    await confirmRootCause(candidateId, evidence);
    // Reload candidates
    const detail = await getRootCauseCandidates(analysisId.trim());
    if (detail.status === "ok" && detail.data) {
      setCandidates(detail.data.candidates ?? []);
    }
  };

  return (
    <div className="space-y-5">
      {/* Configuration */}
      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Analysis Configuration</h3>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
          <div className="md:col-span-2">
            <label className="text-xs text-slate-400 block mb-1">Analysis ID (graph analysis)</label>
            <input
              value={analysisId}
              onChange={(e) => setAnalysisId(e.target.value)}
              onBlur={loadGraphSummary}
              placeholder="Paste analysis_id from Knowledge Graph Explorer"
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-amber-600"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Model</label>
            <select
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            >
              {MODEL_OPTIONS.map((m) => (
                <option key={m.value} value={m.value}>{m.label}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Top-K candidates</label>
            <input
              type="number"
              min={1}
              max={50}
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value) || 10)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
        </div>
        <div className="mt-3">
          <Button onClick={handleRank} disabled={running || !analysisId.trim()}>
            {running
              ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Ranking...</>
              : <><Play className="w-4 h-4 inline mr-1" /> Rank Candidates</>
            }
          </Button>
        </div>
      </Card>

      {/* Graph summary */}
      {graphSummary && (
        <Card>
          <h3 className="text-xs font-semibold text-slate-400 mb-2 uppercase tracking-wide">Graph Readiness</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
            <div>
              <p className="text-slate-500 text-xs">Nodes</p>
              <p className="text-slate-200 font-medium">{graphSummary.n_nodes}</p>
            </div>
            <div>
              <p className="text-slate-500 text-xs">Edges</p>
              <p className="text-slate-200 font-medium">{graphSummary.n_edges}</p>
            </div>
            <div>
              <p className="text-slate-500 text-xs">Labelled Nodes</p>
              <p className="text-slate-200 font-medium">
                {graphSummary.n_labelled_nodes}
                <span className="text-xs text-slate-500 ml-1">
                  / {graphSummary.min_labelled_for_training} min
                </span>
              </p>
            </div>
            <div>
              <p className="text-slate-500 text-xs">Supervised Training</p>
              <p className={`text-sm font-medium ${graphSummary.training_eligible ? "text-green-400" : "text-amber-400"}`}>
                {graphSummary.training_eligible ? "Eligible" : "Not eligible"}
              </p>
            </div>
          </div>
          {graphSummary.node_types_present.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {graphSummary.node_types_present.map((t) => (
                <span key={t} className="text-xs bg-slate-800 text-slate-400 px-1.5 py-0.5 rounded">
                  {t}: {graphSummary.node_type_counts[t]}
                </span>
              ))}
            </div>
          )}
        </Card>
      )}

      {/* Error */}
      {error && (
        <Card className="border-red-800">
          <p className="text-sm text-red-400">{error}</p>
        </Card>
      )}

      {/* Result summary */}
      {rankingResult && (
        <div className="space-y-3">
          <Card>
            <div className="flex items-center justify-between flex-wrap gap-2">
              <div className="flex items-center gap-3 text-sm flex-wrap">
                <span className="text-slate-400">
                  {rankingResult.n_candidates} candidate{rankingResult.n_candidates !== 1 ? "s" : ""}
                </span>
                <span className="text-slate-500">Model: {rankingResult.model_name}</span>
                <SupervisionBadge type={rankingResult.supervision_type} />
              </div>
            </div>
            {rankingResult.warnings.length > 0 && (
              <div className="mt-2 space-y-1">
                {rankingResult.warnings.map((w, i) => (
                  <p key={i} className="text-xs text-amber-400 flex items-start gap-1">
                    <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" /> {w}
                  </p>
                ))}
              </div>
            )}
          </Card>

          <DisclaimerBanner />
        </div>
      )}

      {/* Empty state */}
      {candidates.length === 0 && !running && !rankingResult && (
        <EmptyState
          icon={<GitBranch className="w-12 h-12" />}
          title="No Candidates Yet"
          message="Build a knowledge graph first (Knowledge Graph Explorer), paste the analysis ID above, then click Rank Candidates."
        />
      )}

      {/* Candidate cards */}
      {candidates.length > 0 && (
        <div className="space-y-3">
          {candidates.map((c) => (
            <CandidateCard key={c.id} candidate={c} onConfirm={handleConfirm} />
          ))}
        </div>
      )}

      {/* Candidate graph */}
      {candidates.length > 0 && (
        <RootCauseGraph candidates={candidates} sourceGraph={sourceGraph} />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: GNN Training
// ---------------------------------------------------------------------------

function TrainTab() {
  const [analysisId, setAnalysisId] = useState("");
  const [modelName, setModelName] = useState("gcn");
  const [hiddenChannels, setHiddenChannels] = useState(64);
  const [nEpochs, setNEpochs] = useState(50);
  const [lr, setLr] = useState(0.01);
  const [dropout, setDropout] = useState(0.5);
  const [seed, setSeed] = useState(42);
  const [training, setTraining] = useState(false);
  const [result, setResult] = useState<GnnTrainingResult | null>(null);
  const [error, setError] = useState("");
  const [graphSummary, setGraphSummary] = useState<GnnGraphSummary | null>(null);

  const loadSummary = async () => {
    if (!analysisId.trim()) return;
    try {
      const res = await getGnnGraphSummary(analysisId.trim());
      if (res.status === "ok" && res.data) setGraphSummary(res.data);
    } catch { /* ignore */ }
  };

  const handleTrain = async () => {
    if (!analysisId.trim()) return;
    setTraining(true);
    setError("");
    setResult(null);
    try {
      const res = await trainGnn({
        analysis_id: analysisId.trim(),
        model_name: modelName,
        hidden_channels: hiddenChannels,
        n_epochs: nEpochs,
        lr,
        dropout,
        seed,
      });
      if (res.status === "ok" && res.data) {
        setResult(res.data);
      } else {
        setError("Training request failed");
      }
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Training failed");
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Info banner */}
      <div className="flex items-start gap-2 bg-blue-950/40 border border-blue-800/40 rounded-lg px-3 py-2 text-xs text-blue-300">
        <Info className="w-4 h-4 shrink-0 mt-0.5" />
        <span>
          Supervised GNN training requires at least 10 nodes with a mapped{" "}
          <code className="bg-blue-900/50 px-1 rounded">root_cause_label</code> column in your dataset.
          Without labels, use the Exploratory Baseline in the Rank Candidates tab.
        </span>
      </div>

      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Training Configuration</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div>
            <label className="text-xs text-slate-400 block mb-1">Analysis ID</label>
            <input
              value={analysisId}
              onChange={(e) => setAnalysisId(e.target.value)}
              onBlur={loadSummary}
              placeholder="Graph analysis_id"
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-blue-600"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Architecture</label>
            <select
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            >
              <option value="gcn">GCN — Graph Convolutional Network</option>
              <option value="graphsage">GraphSAGE</option>
              <option value="gat">GAT — Graph Attention Network</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Hidden Channels</label>
            <input
              type="number" min={8} max={512} value={hiddenChannels}
              onChange={(e) => setHiddenChannels(parseInt(e.target.value) || 64)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Epochs</label>
            <input
              type="number" min={5} max={500} value={nEpochs}
              onChange={(e) => setNEpochs(parseInt(e.target.value) || 50)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Learning Rate</label>
            <input
              type="number" step={0.001} min={0.0001} max={0.1} value={lr}
              onChange={(e) => setLr(parseFloat(e.target.value) || 0.01)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Dropout</label>
            <input
              type="number" step={0.05} min={0} max={0.9} value={dropout}
              onChange={(e) => setDropout(parseFloat(e.target.value) || 0.5)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Random Seed</label>
            <input
              type="number" value={seed}
              onChange={(e) => setSeed(parseInt(e.target.value) || 42)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
        </div>

        {/* Architecture compatibility */}
        {graphSummary && (
          <div className="mt-3 pt-3 border-t border-slate-800">
            <p className="text-xs text-slate-500 mb-2">Architecture compatibility:</p>
            <div className="flex flex-wrap gap-2">
              {graphSummary.architecture_compatibility
                .filter((a) => a.id !== "exploratory")
                .map((a) => (
                  <div
                    key={a.id}
                    className={`text-xs px-2 py-1 rounded flex items-center gap-1 ${
                      a.eligible
                        ? "bg-green-900/40 text-green-300"
                        : "bg-red-900/30 text-red-400"
                    }`}
                  >
                    {a.eligible ? <CheckCircle2 className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
                    {a.name}
                    {!a.eligible && a.warnings.length > 0 && (
                      <span className="text-red-500 ml-1" title={a.warnings.join("; ")}>⚠</span>
                    )}
                  </div>
                ))}
            </div>
          </div>
        )}

        <div className="mt-4">
          <Button onClick={handleTrain} disabled={training || !analysisId.trim()}>
            {training
              ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Training...</>
              : <><Zap className="w-4 h-4 inline mr-1" /> Start Training</>
            }
          </Button>
        </div>
      </Card>

      {error && (
        <Card className="border-red-800">
          <p className="text-sm text-red-400">{error}</p>
        </Card>
      )}

      {/* Training result */}
      {result && (
        <Card>
          <h3 className="text-sm font-semibold text-slate-300 mb-3">Training Result</h3>
          <div className="flex items-center gap-2 mb-3">
            <span
              className={`text-xs px-2 py-0.5 rounded font-medium ${
                result.status === "completed"
                  ? "bg-green-900/60 text-green-300"
                  : result.status === "skipped"
                  ? "bg-amber-900/60 text-amber-300"
                  : "bg-red-900/60 text-red-300"
              }`}
            >
              {result.status}
            </span>
            <span className="text-xs text-slate-500">
              Nodes: {result.n_nodes} | Labelled: {result.n_labelled}
            </span>
          </div>

          {result.reason && (
            <p className="text-xs text-amber-400 mb-3">{result.reason}</p>
          )}

          {result.metrics && (
            <div className="space-y-2">
              <p className="text-xs text-slate-500 uppercase tracking-wide">Test Metrics (held-out split)</p>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                {[
                  ["Accuracy", result.metrics.test_accuracy?.toFixed(4)],
                  ["Precision", result.metrics.precision?.toFixed(4) ?? "N/A"],
                  ["Recall", result.metrics.recall?.toFixed(4) ?? "N/A"],
                  ["F1", result.metrics.f1?.toFixed(4) ?? "N/A"],
                ].map(([label, value]) => (
                  <div key={label} className="bg-slate-800 rounded p-2 text-center">
                    <p className="text-xs text-slate-500">{label}</p>
                    <p className="text-sm font-medium text-slate-200">{value}</p>
                  </div>
                ))}
              </div>
              <p className="text-xs text-slate-600 italic">{result.metrics.disclaimer}</p>
              <div className="text-xs text-slate-500">
                Split: train={result.metrics.n_train} / val={result.metrics.n_val} / test={result.metrics.n_test}
              </div>
            </div>
          )}

          {result.experiment_id && (
            <p className="text-xs text-slate-600 mt-2">
              Experiment ID: <code>{result.experiment_id}</code>
            </p>
          )}
        </Card>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Experiments
// ---------------------------------------------------------------------------

function ExperimentsTab() {
  const [experiments, setExperiments] = useState<GnnExperiment[]>([]);
  const [loading, setLoading] = useState(true);
  const [expanded, setExpanded] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const res = await listGnnExperiments();
        if (res.status === "ok" && Array.isArray(res.data)) {
          setExperiments(res.data);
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

  if (experiments.length === 0) {
    return (
      <EmptyState
        icon={<History className="w-12 h-12" />}
        title="No Training Experiments"
        message="Run a GNN training job from the GNN Training tab to see experiments here."
      />
    );
  }

  return (
    <div className="space-y-3">
      {experiments.map((exp) => (
        <Card key={exp.id}>
          <div
            className="flex items-center justify-between cursor-pointer"
            onClick={() => setExpanded(expanded === exp.id ? null : exp.id)}
          >
            <div className="flex items-center gap-3 flex-wrap">
              <span
                className={`text-xs px-2 py-0.5 rounded ${
                  exp.status === "completed"
                    ? "bg-green-900/50 text-green-300"
                    : exp.status === "skipped"
                    ? "bg-amber-900/50 text-amber-300"
                    : exp.status === "failed"
                    ? "bg-red-900/50 text-red-300"
                    : "bg-slate-700 text-slate-300"
                }`}
              >
                {exp.status}
              </span>
              <span className="text-sm text-slate-200">{exp.model_name}</span>
              <span className="text-xs text-slate-500">{exp.created_at?.slice(0, 19).replace("T", " ")}</span>
            </div>
            {expanded === exp.id
              ? <ChevronDown className="w-4 h-4 text-slate-500" />
              : <ChevronRight className="w-4 h-4 text-slate-500" />
            }
          </div>

          {expanded === exp.id && (
            <div className="mt-3 pt-3 border-t border-slate-800 space-y-3">
              {exp.error_message && (
                <p className="text-xs text-red-400">{exp.error_message}</p>
              )}
              {exp.metrics && (
                <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                  {Object.entries(exp.metrics)
                    .filter(([k]) => !["disclaimer", "split_method", "seed"].includes(k))
                    .map(([k, v]) => (
                      <div key={k} className="bg-slate-800 rounded p-2 text-center">
                        <p className="text-xs text-slate-500">{k}</p>
                        <p className="text-sm font-medium text-slate-200">
                          {typeof v === "number" ? v.toFixed(4) : String(v)}
                        </p>
                      </div>
                    ))}
                </div>
              )}
              {exp.train_history && exp.train_history.length > 0 && (
                <div>
                  <p className="text-xs text-slate-500 mb-1">Training history (last 5 epochs):</p>
                  <div className="space-y-0.5">
                    {exp.train_history.slice(-5).map((h) => (
                      <div key={h.epoch} className="flex gap-4 text-xs font-mono text-slate-400">
                        <span>epoch {h.epoch}</span>
                        <span>train_loss={h.train_loss}</span>
                        <span>val_loss={h.val_loss}</span>
                        <span>val_acc={h.val_acc}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              <p className="text-xs text-slate-600">ID: {exp.id}</p>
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

export default function RootCauseAnalysis() {
  const [activeTab, setActiveTab] = useState("rank");

  return (
    <div>
      <PageHeader
        title="Root-Cause Analysis"
        description="Rank possible root causes using graph heuristics or GNN models. Confirm with physical evidence."
      />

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
                  ? "border-amber-500 text-amber-400"
                  : "border-transparent text-slate-500 hover:text-slate-300"
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      {activeTab === "rank" && <RankTab />}
      {activeTab === "train" && <TrainTab />}
      {activeTab === "experiments" && <ExperimentsTab />}
    </div>
  );
}

function RootCauseGraph({ candidates, sourceGraph }: { candidates: RootCauseCandidate[]; sourceGraph: GraphData | null }) {
  const graphData: GraphData = { nodes: [], edges: [] };

  if (sourceGraph) {
    graphData.nodes = sourceGraph.nodes.map((node) => ({
      data: { ...node.data },
    }));
    graphData.edges = sourceGraph.edges.map((edge) => ({
      data: { ...edge.data },
    }));
  }

  const existingIds = new Set(graphData.nodes.map((node) => node.data.id));

  candidates.forEach((candidate) => {
    const candidateId = candidate.node_id || `candidate-${candidate.rank}`;

    if (!existingIds.has(candidateId)) {
      graphData.nodes.push({
        data: {
          id: candidateId,
          label: `#${candidate.rank} ${candidate.candidate_description}`,
          type: "root_cause_candidate",
          verification_status: candidate.verification_status,
          score: candidate.score,
          evidence: candidate.evidence || undefined,
        },
      });
    } else {
      const existing = graphData.nodes.find((node) => node.data.id === candidateId);
      if (existing) {
        existing.data.type = "root_cause_candidate";
        existing.data.label = `#${candidate.rank} ${candidate.candidate_description}`;
        existing.data.verification_status = candidate.verification_status;
        existing.data.score = candidate.score;
      }
    }

    const supportNodes = candidate.supporting_nodes.length
      ? candidate.supporting_nodes
      : candidate.evidence_paths.flat().filter((value, index, values) => values.indexOf(value) === index);

    supportNodes.forEach((nodeLabel, index) => {
      const supportId = `support-${candidate.rank}-${index}-${nodeLabel}`;
      if (!existingIds.has(supportId)) {
        graphData.nodes.push({
          data: {
            id: supportId,
            label: nodeLabel,
            type: "symptom",
            score: candidate.score,
          },
        });
        existingIds.add(supportId);
      }
      graphData.edges.push({
        data: {
          id: `candidate-edge-${candidate.rank}-${index}`,
          source: candidateId,
          target: supportId,
          type: "supports",
          verification_status: candidate.verification_status,
          confidence: candidate.score,
        },
      });
    });

    candidate.evidence_paths.forEach((path, pathIndex) => {
      let previousId = candidateId;
      path.forEach((step, stepIndex) => {
        const stepId = `path-${candidate.rank}-${pathIndex}-${stepIndex}-${step}`;
        if (!existingIds.has(stepId)) {
          graphData.nodes.push({
            data: {
              id: stepId,
              label: step,
              type: stepIndex === path.length - 1 ? "root_cause_candidate" : "symptom",
              score: candidate.score,
            },
          });
          existingIds.add(stepId);
        }
        if (stepIndex === 0) {
          graphData.edges.push({
            data: {
              id: `path-edge-${candidate.rank}-${pathIndex}-${stepIndex}`,
              source: previousId,
              target: stepId,
              type: "evidence_path",
              verification_status: candidate.verification_status,
              confidence: candidate.score,
            },
          });
        } else {
          graphData.edges.push({
            data: {
              id: `path-edge-${candidate.rank}-${pathIndex}-${stepIndex}`,
              source: previousId,
              target: stepId,
              type: "evidence_path",
              verification_status: candidate.verification_status,
              confidence: candidate.score,
            },
          });
        }
        previousId = stepId;
      });
    });
  });

  if (graphData.nodes.length === 0) return null;

  return (
    <Card>
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-semibold text-slate-300 flex items-center gap-2">
          <Network className="w-4 h-4 text-amber-400" /> Ranked Root-Cause Graph
        </h3>
        <span className="text-xs text-slate-500">Candidate nodes are shown as amber stars</span>
      </div>
      <div className="h-[520px]">
        <CytoscapeGraph data={graphData} layout="cose-bilkent" />
      </div>
    </Card>
  );
}
