# Requirements — Evaluation and Reporting

## Overview
Run evaluation experiments across all modalities, track metrics from actual experiments, compare experiments, and generate downloadable PDF and CSV reports. Metrics only from completed experiments — never fabricated.

## Current State
- Service stubs present ⚠️
- API endpoints wired ⚠️
- Frontend pages `ModelEvaluation.tsx`, `ExperimentComparison.tsx`, `Reports.tsx`: empty state ❌

## Requirements

### REQ-EVAL-01: Experiment Types
| Experiment | Required data |
|-----------|--------------|
| image_only | Image dataset with anomaly labels |
| sensor_only | Sensor dataset with anomaly_label mapped |
| text_only | Text dataset with label column mapped |
| fusion_image_sensor | Matched image+sensor groups |
| fusion_image_text | Matched image+text groups |
| fusion_sensor_text | Matched sensor+text groups |
| fusion_full | All three modalities matched |
| graph_analysis | Graph built from analysis results |
| root_cause_ranking | Root-cause candidates + ground truth labels |
| rag_retrieval | RAG index with relevance judgments |
| llm_grounding | LLM explanation with human review |

Fusion experiments only run when matched groups exist from multimodal matching.

### REQ-EVAL-02: Metrics by Type
**Classification** (image/sensor/text/fusion):
- Accuracy, Precision (weighted), Recall (weighted), F1 (weighted).
- ROC-AUC (binary/macro), PR-AUC.
- Confusion matrix.

**Ranking** (root-cause):
- Hit@K (K=1,3,5,10), MRR.

**Retrieval** (RAG):
- Recall@K, MRR.

**If no labels** → store `{ "message": "No labeled data available for evaluation" }` in metrics — never fabricate values.

### REQ-EVAL-03: Data Leakage Prevention
- `by_machine`: split machine IDs into train/test sets — all records of a machine in the same split.
- `by_time`: sort by timestamp, last `split_ratio`% as test.
- `random`: stratified random split.
- Default: `by_machine` when machine_id is mapped; else `by_time` if timestamp exists; else `random`.

### REQ-EVAL-04: Experiment Tracking
Stored in `experiments` table:
- experiment_type, model_name, dataset_ids, config, status (pending/running/completed/failed).
- metrics (JSON), train_history (list of {epoch, train_loss, val_loss, train_acc, val_acc}).
- split_method, split_ratio.
- created_at, started_at, completed_at.

### REQ-EVAL-05: Report Generation

**Included in every report:**
- Report type and generation timestamp.
- Dataset metadata (name, n_records, type, status).
- Model configuration (model_name, params).
- Actual predictions summary (n_anomalies, n_normal).
- Graph visualization export (if graph analysis).
- Ranked root causes (if root-cause analysis).
- Supporting evidence summary.
- Computed metrics (from completed experiments only).
- Limitations section.

**Formats:** PDF (reportlab) and CSV.

### REQ-EVAL-06: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/evaluation/run | Start evaluation experiment |
| GET | /api/evaluation | List experiments |
| GET | /api/evaluation/{id} | Experiment detail with metrics + history |
| GET | /api/evaluation/compare | Compare multiple (ids= param) |
| POST | /api/reports/generate | Generate PDF or CSV report |
| GET | /api/reports/{id} | Download report file |
| GET | /api/reports | List all reports |

### REQ-EVAL-07: Frontend

**Model Evaluation page:**
- Experiment type selector.
- Dataset + model selectors.
- Split method + ratio configuration.
- Run button (progress indicator).
- Experiment list table: type, model, status, key metric, date.
- Detail view: full metrics, confusion matrix heatmap, ROC curve, training history chart.

**Experiment Comparison page:**
- Multi-select experiments.
- Side-by-side metric table.
- Bar chart comparing key metrics.
- Best result highlighted per metric.

**Reports page:**
- Report type selector.
- Analysis/experiment selector.
- Format toggle (PDF/CSV).
- Generate button.
- Reports list with download link.

## Acceptance Criteria
- Evaluation with labeled sensor data → metrics dict with `f1` key.
- Evaluation with no labels → metrics message, not zeros.
- Comparison with 2 experiments → both appear in response.
- PDF report generated → file exists on disk.
- CSV report → parseable with pandas.
- No experiment shows metrics unless status = "completed".
