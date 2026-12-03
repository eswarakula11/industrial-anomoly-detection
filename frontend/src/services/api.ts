/** Typed API client for backend communication. */

import axios from "axios";
import { auth } from "@/lib/firebase";
import type {
  ApiResponse,
  AnomalyDetectionOptions,
  Dataset,
  DatasetDetail,
  DatasetPreview,
  TabularAnomalyResult,
} from "@/types";

const client = axios.create({
  baseURL: "/api",
  timeout: 300000,
  headers: { "Content-Type": "application/json" },
});

client.interceptors.request.use(async (config) => {
  const user = auth.currentUser;
  if (user) {
    config.headers.set("Authorization", `Bearer ${await user.getIdToken()}`);
  }
  return config;
});

// Response interceptor to unwrap envelope
client.interceptors.response.use(
  (response) => response.data,
  (error) => {
    if (error.response?.data) {
      return Promise.reject(error.response.data);
    }
    return Promise.reject({ status: "error", data: null, error: { code: "NETWORK_ERROR", message: error.message, details: [] } });
  }
);

// --- Health ---
export async function checkHealth(): Promise<ApiResponse<{ status: string; service: string }>> {
  return client.get("/health");
}

// --- Datasets ---
export async function uploadDataset(files: File[], name: string, type: string = "auto"): Promise<ApiResponse<unknown>> {
  const formData = new FormData();
  files.forEach((f) => formData.append("files", f));
  formData.append("dataset_name", name);
  formData.append("dataset_type", type);
  return client.post("/datasets/upload", formData, { headers: { "Content-Type": "multipart/form-data" } });
}

export async function listDatasets(): Promise<ApiResponse<Dataset[]>> {
  return client.get("/datasets");
}

export async function getDataset(id: string): Promise<ApiResponse<DatasetDetail>> {
  return client.get(`/datasets/${id}`);
}

export async function getDatasetPreview(id: string): Promise<ApiResponse<DatasetPreview>> {
  return client.get(`/datasets/${id}/preview`);
}

export async function runDatasetAnomalyDetection(
  id: string,
  options: AnomalyDetectionOptions
): Promise<ApiResponse<TabularAnomalyResult>> {
  return client.post(`/datasets/${id}/anomaly-detection`, { options });
}

export async function explainUploadedAnomaly(params: {
  dataset_id: string;
  row_id: number;
  options: AnomalyDetectionOptions;
}): Promise<ApiResponse<{
  status: string;
  model?: string;
  generated_text?: string;
  message?: string;
  disclaimer?: string;
}>> {
  return client.post("/llm/explain-uploaded-anomaly", params);
}

export async function saveMappings(id: string, mappings: Record<string, string | string[]>): Promise<ApiResponse<unknown>> {
  return client.put(`/datasets/${id}/mappings`, mappings);
}

export async function deleteDataset(id: string): Promise<ApiResponse<unknown>> {
  return client.delete(`/datasets/${id}`);
}

export async function getCurrentWorkflow(): Promise<ApiResponse<any>> {
  return client.get("/datasets/workflow/current");
}

// --- Generic API helpers for stubs ---
export async function postStub(path: string, body: unknown): Promise<ApiResponse<unknown>> {
  return client.post(path, body);
}

export async function getStub(path: string): Promise<ApiResponse<unknown>> {
  return client.get(path);
}

export async function patchStub(path: string, body: unknown): Promise<ApiResponse<unknown>> {
  return client.patch(path, body);
}

// --- Root-Cause Analysis ---
import type {
  RootCauseRankingResult,
  RootCauseCandidate,
  GnnGraphSummary,
  GnnTrainingResult,
  GnnExperiment,
} from "@/types";

export async function rankRootCauses(
  analysisId: string,
  modelName: string = "exploratory",
  topK: number = 10
): Promise<ApiResponse<RootCauseRankingResult>> {
  return client.post("/root-cause/rank", {
    analysis_id: analysisId,
    model_name: modelName,
    top_k: topK,
  });
}

export async function getRootCauseCandidates(
  analysisId: string
): Promise<ApiResponse<{ candidates: RootCauseCandidate[]; disclaimer?: string }>> {
  return client.get(`/root-cause/${analysisId}`);
}

export async function confirmRootCause(
  candidateId: string,
  confirmationEvidence: string,
  confirmedBy: string = "user"
): Promise<ApiResponse<{ candidate_id: string; status: string; message: string }>> {
  return client.post(`/root-cause/${candidateId}/confirm`, {
    confirmation_evidence: confirmationEvidence,
    confirmed_by: confirmedBy,
  });
}

// --- GNN ---
export async function getGnnGraphSummary(
  analysisId: string
): Promise<ApiResponse<GnnGraphSummary>> {
  return client.get("/gnn/graph/summary", { params: { analysis_id: analysisId } });
}

export async function listGnnModels(): Promise<
  ApiResponse<{ architectures: unknown[]; model_runs: unknown[]; n_model_runs: number }>
> {
  return client.get("/gnn/models");
}

export async function trainGnn(params: {
  analysis_id: string;
  model_name?: string;
  hidden_channels?: number;
  n_epochs?: number;
  lr?: number;
  dropout?: number;
  seed?: number;
  test_split?: number;
  val_split?: number;
}): Promise<ApiResponse<GnnTrainingResult>> {
  return client.post("/gnn/train", params);
}

export async function listGnnExperiments(
  analysisId?: string
): Promise<ApiResponse<GnnExperiment[]>> {
  return client.get("/gnn/experiments", {
    params: analysisId ? { analysis_id: analysisId } : {},
  });
}

export async function getGnnExperiment(
  experimentId: string
): Promise<ApiResponse<GnnExperiment>> {
  return client.get(`/gnn/experiments/${experimentId}`);
}

export async function runGnnAnalysis(params: {
  analysis_id: string;
  model_name?: string;
  top_k?: number;
}): Promise<ApiResponse<RootCauseRankingResult>> {
  return client.post("/gnn/analyze", params);
}

export async function getGnnResults(
  analysisId: string
): Promise<ApiResponse<{ n_candidates: number; candidates: RootCauseCandidate[]; disclaimer: string }>> {
  return client.get(`/gnn/results/${analysisId}`);
}

// --- XAI / Explainability ---
import type {
  XaiSummary,
  XaiMethod,
  XaiExplanation,
  ImageExplainResult,
  SensorExplainResult,
  TextExplainResult,
  GraphExplainResult,
} from "@/types";

export async function getXaiSummary(): Promise<ApiResponse<XaiSummary>> {
  return client.get("/explain/summary");
}

export async function listXaiMethods(): Promise<ApiResponse<{ methods: XaiMethod[] }>> {
  return client.get("/explain/methods");
}

export async function getCompatibleMethods(
  modelRunId: string
): Promise<ApiResponse<{ compatible_methods: string[]; model_name: string; method_descriptions: Record<string, string> }>> {
  return client.get("/explain/compatible-methods", { params: { model_run_id: modelRunId } });
}

export async function listExplanations(params?: {
  analysis_id?: string;
  method?: string;
  limit?: number;
}): Promise<ApiResponse<XaiExplanation[]>> {
  return client.get("/explain/explanations", { params: params || {} });
}

export async function getExplanation(
  explanationId: string
): Promise<ApiResponse<XaiExplanation>> {
  return client.get(`/explain/explanations/${explanationId}`);
}

export async function explainImage(params: {
  model_run_id: string;
  record_id: string;
  method?: string;
  target_class?: number | null;
}): Promise<ApiResponse<ImageExplainResult>> {
  return client.post("/explain/image/explain", params);
}

export async function explainSensor(params: {
  model_run_id: string;
  record_id: string;
  method?: string;
}): Promise<ApiResponse<SensorExplainResult>> {
  return client.post("/explain/sensor/explain", params);
}

export async function explainText(params: {
  record_id: string;
  model_run_id?: string;
  method?: string;
}): Promise<ApiResponse<TextExplainResult>> {
  return client.post("/explain/text/explain", params);
}

export async function explainGraph(params: {
  analysis_id: string;
  node_id: string;
  method?: string;
  model_run_id?: string;
  max_depth?: number;
}): Promise<ApiResponse<GraphExplainResult>> {
  return client.post("/explain/gnn/explain", params);
}

// --- RAG ---
import type {
  RagDocument,
  RagIndexStatus,
  RagChunk,
  RetrievedSource,
  LlmStatus,
  Conversation,
  ChatResult,
  InvestigationRun,
} from "@/types";

export async function getRagStatus(): Promise<ApiResponse<RagIndexStatus>> {
  return client.get("/rag/status");
}

export async function listRagDocuments(): Promise<ApiResponse<RagDocument[]>> {
  return client.get("/rag/documents");
}

export async function getRagDocument(
  documentId: string
): Promise<ApiResponse<RagDocument & { chunk_previews: RagChunk[] }>> {
  return client.get(`/rag/documents/${documentId}`);
}

export async function deleteRagDocument(
  documentId: string
): Promise<ApiResponse<{ document_id: string; message: string }>> {
  return client.delete(`/rag/documents/${documentId}`);
}

export async function reindexDocument(
  documentId: string
): Promise<ApiResponse<{ document_id: string; n_reindexed: number; status: string }>> {
  return client.post(`/rag/reindex/${documentId}`, {});
}

export async function ragRetrieve(params: {
  query: string;
  top_k?: number;
  document_id?: string;
}): Promise<ApiResponse<{ results: RetrievedSource[]; query: string; n_results: number; score_semantics: string }>> {
  return client.post("/rag/retrieve", params);
}

export async function listRagChunks(params?: {
  document_id?: string;
  page?: number;
  page_size?: number;
}): Promise<ApiResponse<{ total: number; items: RagChunk[] }>> {
  return client.get("/rag/chunks", { params: params || {} });
}

// --- LLM ---
export async function getLlmStatus(): Promise<ApiResponse<LlmStatus>> {
  return client.get("/llm/status");
}

export async function sendChatMessage(params: {
  question: string;
  conversation_id?: string;
  analysis_id?: string;
  machine_id?: string;
  top_k_retrieve?: number;
}): Promise<ApiResponse<ChatResult>> {
  return client.post("/llm/chat", params);
}

export async function listConversations(): Promise<ApiResponse<Conversation[]>> {
  return client.get("/llm/conversations");
}

export async function getConversation(
  conversationId: string
): Promise<ApiResponse<Conversation>> {
  return client.get(`/llm/conversations/${conversationId}`);
}

export async function deleteConversationApi(
  conversationId: string
): Promise<ApiResponse<{ deleted: string }>> {
  return client.delete(`/llm/conversations/${conversationId}`);
}

export async function investigateRootCause(params: {
  candidate_id: string;
  top_k_retrieve?: number;
}): Promise<ApiResponse<InvestigationRun>> {
  return client.post("/llm/investigate", params);
}

export async function getInvestigation(
  investigationId: string
): Promise<ApiResponse<InvestigationRun>> {
  return client.get(`/llm/investigate/${investigationId}`);
}

export async function generateLlmExplanation(params: {
  analysis_id: string;
  include_image?: boolean;
  include_sensor?: boolean;
  include_text?: boolean;
  include_graph?: boolean;
  include_rag?: boolean;
}): Promise<ApiResponse<{ status: string; explanation_id?: string; generated_text?: string; evidence_summary?: unknown }>> {
  return client.post("/llm/explain", params);
}

// --- Evaluation / Reports (Phase 12) ---
import type {
  EvaluationRun,
  ReportRecord,
} from "@/types";

export async function listEvaluationRuns(filters?: {
  experiment_type?: string;
  status?: string;
  limit?: number;
}): Promise<ApiResponse<EvaluationRun[]>> {
  return client.get("/evaluation/runs", { params: filters || {} });
}

export async function compareEvaluations(
  experimentIds: string[]
): Promise<ApiResponse<unknown>> {
  return client.post("/evaluation/compare", { experiment_ids: experimentIds });
}

export async function generateReport(params: {
  report_type: string;
  analysis_id?: string;
  format: string;
  include_experiments?: string[];
}): Promise<ApiResponse<{ report_id: string; file_path: string; format: string; disclaimer: string }>> {
  return client.post("/reports/generate", params);
}

export async function listReports(): Promise<ApiResponse<ReportRecord[]>> {
  return client.get("/reports");
}

export async function getReport(reportId: string): Promise<ApiResponse<ReportRecord>> {
  return client.get(`/reports/${reportId}`);
}
