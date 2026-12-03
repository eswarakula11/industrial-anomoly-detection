/** Shared TypeScript type definitions. */

export interface ApiResponse<T> {
  status: "ok" | "error";
  data: T | null;
  error: ApiError | null;
}

export interface ApiError {
  code: string;
  message: string;
  details: unknown[];
}

export interface Dataset {
  id: string;
  name: string;
  type: "image" | "sensor" | "text" | "multimodal" | "document" | "unknown";
  status: "uploaded" | "mapped" | "analyzed";
  n_records: number;
  n_files: number;
  created_at: string;
}

export interface DatasetFile {
  id: string;
  filename: string;
  file_type: string;
  file_size: number;
}

export interface DatasetColumn {
  id: string;
  column_name: string;
  dtype: string;
  n_missing: number;
  n_unique: number;
  sample_values: unknown[];
  suggested_role: string | null;
}

export interface DatasetMapping {
  id: string;
  role: string;
  column_name: string;
  is_custom: boolean;
}

export interface DatasetDetail extends Dataset {
  files: DatasetFile[];
  columns: DatasetColumn[];
  mappings: DatasetMapping[];
}

export interface DatasetPreview {
  rows: number;
  columns: number;
  column_names: string[];
  missing_values: number;
  missing_by_column: Record<string, number>;
  numerical_features: string[];
  sensor_features: string[];
  categorical_features: string[];
  datetime_features: string[];
  preview: Array<Record<string, unknown>>;
  source_files: string[];
}

export interface TabularAnomalyRecord {
  row_id: number;
  score: number;
  prediction: "NORMAL" | "POTENTIAL ANOMALY";
  row: Record<string, unknown>;
  sensor_values: Record<string, unknown>;
  detection_methods: string[];
  method_scores: Record<string, number>;
  important_features: Array<{
    feature: string;
    value: unknown;
    baseline: unknown;
    deviation: number;
  }>;
  reason: string;
}

export interface AnomalyDetectionOptions {
  methods: string[];
  limits: Record<string, { min?: number; max?: number }>;
  score_threshold: number;
  z_score_threshold: number;
  iqr_multiplier: number;
  multivariate_threshold: number;
  graph_deviation_threshold: number;
  n_neighbors: number;
}

export interface TabularAnomalyResult {
  status: string;
  detection_status: string;
  detection_name: string;
  graph_method: string;
  threshold: number;
  selected_methods: string[];
  method_names: Record<string, string>;
  method_status: Record<string, string>;
  options: AnomalyDetectionOptions;
  sensor_columns: string[];
  dataset: DatasetPreview;
  summary: {
    total_records: number;
    normal_records: number;
    anomalies: number;
    anomaly_percentage: number;
  };
  records: TabularAnomalyRecord[];
  graph: GraphData;
  feature_baselines: Record<string, unknown>;
  dataset_id: string;
  source_files: string[];
}

export interface DashboardStats {
  n_datasets: number;
  n_image_records: number;
  n_sensor_records: number;
  n_text_records: number;
  n_machines: number;
  n_inspections: number;
  n_anomalies: number;
  n_root_cause_candidates: number;
  model_status: string;
  rag_status: string;
  recent_analyses: RecentAnalysis[];
}

export interface RecentAnalysis {
  id: string;
  type: string;
  status: string;
  created_at: string;
}

export interface GraphNode {
  data: {
    id: string;
    label: string;
    type: string;
    record_id?: string;
    source_dataset?: string;
    source_file?: string;
    timestamp?: string;
    verification_status?: string;
    confidence?: number | null;
    prediction?: string | null;
    score?: number | null;
    evidence?: string;
  };
}

export interface GraphEdge {
  data: {
    id: string;
    source: string;
    target: string;
    type: string;
    verification_status?: string;
    confidence?: number | null;
    evidence?: string;
    provenance?: string;
  };
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface RootCauseCandidate {
  id: string;
  analysis_id: string | null;
  node_id: string | null;
  rank: number;
  score: number;
  model_name: string;
  supervision_type: "trained" | "exploratory";
  verification_status: "hypothetical" | "confirmed" | "inferred" | "verified";
  candidate_description: string;
  machine_id: string | null;
  component_id: string | null;
  supporting_nodes: string[];
  evidence_paths: string[][];
  source_records: string[];
  evidence: string | null;
  created_at: string | null;
}

export interface RootCauseRankingResult {
  analysis_id: string;
  model_name: string;
  supervision_type: "trained" | "exploratory";
  n_candidates: number;
  candidates: RootCauseCandidate[];
  warnings: string[];
  disclaimer: string;
}

export interface GnnArchitecture {
  id: string;
  name: string;
  description: string;
  supports_training: boolean;
  requires_labels: boolean;
  min_nodes: number;
  paper: string;
}

export interface GnnArchitectureCompatibility {
  id: string;
  name: string;
  eligible: boolean;
  warnings: string[];
}

export interface GnnGraphSummary {
  n_nodes: number;
  n_edges: number;
  feature_dim: number;
  node_types_present: string[];
  node_type_counts: Record<string, number>;
  n_nodes_with_score: number;
  features_used: string[];
  n_labelled_nodes: number;
  min_labelled_for_training: number;
  training_eligible: boolean;
  architecture_compatibility: GnnArchitectureCompatibility[];
}

export interface GnnTrainingResult {
  experiment_id: string;
  model_run_id?: string;
  status: "completed" | "failed" | "skipped" | "running";
  reason?: string;
  metrics?: {
    test_accuracy: number;
    test_loss: number;
    best_val_loss: number;
    precision: number | null;
    recall: number | null;
    f1: number | null;
    n_train: number;
    n_val: number;
    n_test: number;
    n_classes: number;
    disclaimer: string;
  };
  n_nodes: number;
  n_labelled: number;
}

export interface GnnExperiment {
  id: string;
  experiment_type: string;
  model_name: string;
  config: Record<string, unknown>;
  status: string;
  metrics: Record<string, unknown> | null;
  train_history: Array<{ epoch: number; train_loss: number; val_loss: number; val_acc: number }> | null;
  error_message: string | null;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
}

export interface Experiment {
  id: string;
  experiment_type: string;
  model_name: string;
  status: string;
  metrics: Record<string, number>;
  created_at: string;
}

export interface RetrievalResult {
  text: string;
  document_title: string;
  page: number;
  section: string;
  source_file: string;
  relevance_score: number;
}

// ---------------------------------------------------------------------------
// XAI / Explainability
// ---------------------------------------------------------------------------

export interface XaiSummary {
  total_explanations: number;
  by_method: Record<string, number>;
  by_model: Record<string, number>;
  available_methods: string[];
  method_descriptions: Record<string, string>;
}

export interface XaiMethod {
  id: string;
  description: string;
  compatible_models: string[];
}

export interface FeatureContribution {
  feature: string;
  shap_value?: number;
  importance?: number;
  sensor_value?: number;
  note?: string;
}

export interface EntityHighlight {
  entity_text: string;
  entity_type: string;
  span_start: number | null;
  span_end: number | null;
  confidence: number | null;
  extraction_method: string;
}

export interface AnnotatedSegment {
  text: string;
  entity_type: string | null;
  confidence: number | null;
}

export interface SubgraphNode {
  id: string;
  type: string;
  label: string;
  score: number;
  verification_status: string;
  importance_score: number;
  is_target: boolean;
}

export interface SubgraphEdge {
  source: string;
  target: string;
  type: string;
  verification_status: string;
  evidence: string | null;
}

export interface EvidencePath {
  path: Array<{ id: string; label: string; type: string }>;
  length: number;
}

export interface XaiExplanation {
  id: string;
  analysis_id: string | null;
  method: string | null;
  model_name: string | null;
  verification_status: string;
  source_record_ids: string[];
  structured_sections: Record<string, unknown> | null;
  evidence_summary: Record<string, unknown> | null;
  generated_text: string | null;
  created_at: string | null;
}

export interface ImageExplainResult {
  status: string;
  explanation_id?: string;
  method?: string;
  model_name?: string;
  gradcam_path?: string;
  gradcam_url?: string;
  anomaly_map_path?: string;
  anomaly_map_url?: string;
  anomaly_score?: number;
  image_path?: string;
  target_class?: number | null;
  description?: string;
  disclaimer?: string;
  message?: string;
  compatible_methods?: string[];
}

export interface SensorExplainResult {
  status: string;
  explanation_id?: string;
  method?: string;
  model_name?: string;
  shap_values?: Record<string, number>;
  feature_importance?: Record<string, number>;
  feature_contributions?: FeatureContribution[];
  description?: string;
  disclaimer?: string;
  note?: string;
  message?: string;
}

export interface TextExplainResult {
  status: string;
  explanation_id?: string;
  method?: string;
  text_content?: string;
  n_entities?: number;
  entities?: EntityHighlight[];
  annotated_segments?: AnnotatedSegment[];
  description?: string;
  disclaimer?: string;
  message?: string;
}

export interface GraphExplainResult {
  status: string;
  explanation_id?: string;
  method?: string;
  target_node_id?: string;
  max_depth?: number;
  n_subgraph_nodes?: number;
  n_subgraph_edges?: number;
  nodes?: SubgraphNode[];
  edges?: SubgraphEdge[];
  evidence_paths?: EvidencePath[];
  importance_scores?: Record<string, number>;
  node_importances?: Array<{ node_uuid: string; importance: number; node_type: string; label: string }>;
  edge_importances?: Array<{ source_uuid: string; target_uuid: string; importance: number }>;
  description?: string;
  disclaimer?: string;
  message?: string;
}

// ---------------------------------------------------------------------------
// RAG / LLM
// ---------------------------------------------------------------------------

export interface RagDocument {
  id: string;
  title: string;
  source_file: string;
  file_type: string;
  document_type: string | null;
  n_chunks: number;
  n_tokens: number | null;
  status: string;
  embedding_model: string | null;
  ingested_at: string | null;
}

export interface RagChunk {
  id: string;
  document_id: string;
  chunk_index: number;
  text: string;
  page: number | null;
  section: string | null;
  token_count: number | null;
  has_embedding: boolean;
}

export interface RagIndexStatus {
  n_documents: number;
  n_chunks: number;
  n_indexed_chunks: number;
  n_retrievals: number;
  embedding_model: string;
  embedding_model_loaded: boolean;
  faiss_index_size: number;
  faiss_available: boolean;
  index_path: string;
}

export interface RetrievedSource {
  text: string;
  document_title: string;
  page: number | null;
  section: string | null;
  source_file: string;
  relevance_score: number;
}

export interface Citation {
  document_title: string | null;
  page: number | null;
  section: string | null;
  source_file: string | null;
  relevance_score: number | null;
  text_preview: string;
}

export interface LlmStatus {
  configured: boolean;
  model: string | null;
  base_url: string | null;
  status: "ready" | "not_configured";
  message: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  citations: Citation[];
  llm_model: string | null;
  created_at: string | null;
}

export interface Conversation {
  id: string;
  title: string | null;
  n_messages: number;
  analysis_id: string | null;
  machine_id: string | null;
  messages?: ChatMessage[];
  created_at: string | null;
  last_message_at?: string | null;
}

export interface ChatResult {
  status: string;
  conversation_id: string;
  message_id: string;
  answer: string;
  citations: Citation[];
  retrieved_sources: RetrievedSource[];
}

export interface InvestigationRun {
  id: string;
  candidate_id: string | null;
  analysis_id: string | null;
  status: string;
  investigation_summary: string | null;
  supporting_evidence: unknown[];
  contradictory_evidence: unknown[];
  missing_evidence: unknown[];
  suggested_steps: unknown[];
  citations: Citation[];
  retrieved_passages: RetrievedSource[];
  llm_model: string | null;
  error_message: string | null;
  created_at: string | null;
  completed_at: string | null;
  disclaimer: string;
}

// ---------------------------------------------------------------------------
// Evaluation / Reports (Phase 12)
// ---------------------------------------------------------------------------

export interface EvaluationMetrics {
  n_samples?: number;
  class_distribution?: Record<string, number>;
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  roc_auc?: number;
  pr_auc?: number;
  confusion_matrix?: number[][];
  mrr?: number;
  map?: number;
  hits_at_1?: number;
  hits_at_3?: number;
  hits_at_5?: number;
  message?: string;
  disclaimer?: string;
  [key: string]: unknown;
}

export interface EvaluationRun {
  id: string;
  experiment_type: string;
  model_name: string;
  status: string;
  config: Record<string, unknown> | null;
  metrics: EvaluationMetrics | null;
  train_history: unknown[] | null;
  split_method: string | null;
  split_ratio: number | null;
  error_message: string | null;
  created_at: string | null;
  completed_at: string | null;
}

export interface ReportRecord {
  id: string;
  report_type: string;
  format: string;
  content_path: string | null;
  file_exists: boolean;
  report_metadata: Record<string, unknown> | null;
  created_at: string | null;
}
