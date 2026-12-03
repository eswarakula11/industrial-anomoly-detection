# API Documentation

Base URL: `http://localhost:8000`

Interactive docs available at `/docs` (Swagger UI) when backend is running.

## Response Envelope
All responses use a consistent JSON envelope:
```json
{ "status": "ok", "data": {...}, "error": null }
```
```json
{ "status": "error", "data": null, "error": { "code": "...", "message": "..." } }
```

---

## Health
### GET /api/health
Returns service health status.

---

## Datasets

### POST /api/datasets/upload
Upload files and auto-inspect schema.
- **Content-Type**: multipart/form-data
- **Body**: files (one or more), dataset_name, dataset_type
- **Response**: dataset_id, inspection report (columns, dtypes, missing, duplicates, suggested mappings)

### GET /api/datasets
List all datasets.
- **Response**: array of { id, name, type, status, n_records, created_at }

### GET /api/datasets/{dataset_id}
Get dataset detail with schema and validation info.
- **Response**: { id, name, type, files, columns, mappings, validation }

### GET /api/datasets/{dataset_id}/preview
Read the selected uploaded CSV using Pandas and return its row/column counts, missing-value summary, inferred numerical/categorical features, and a ten-row preview.

### POST /api/datasets/{dataset_id}/anomaly-detection
Run Isolation Forest and unsupervised graph anomaly detection on the selected dataset's actual CSV records.
- **Body**: `{ "threshold": 0.95 }` (anomaly score threshold between 0 and 1)
- **Response**: dataset preview, normal/anomaly counts, per-record scores and original values, supervised metrics only when interpretable labels are present, and Cytoscape nodes/edges built from feature-space nearest neighbors.
- **Models**: Isolation Forest baseline plus a self-supervised GraphSAGE feature-reconstruction model when PyTorch Geometric is installed; otherwise the graph-neighbor baseline is explicitly identified.

### PUT /api/datasets/{dataset_id}/mappings
Save user-confirmed column mappings.
- **Body**: { machine_id: "col_name", timestamp: "col_name", sensor_columns: [...], ... }
- **Response**: saved mappings

### DELETE /api/datasets/{dataset_id}
Delete dataset and associated files.

### POST /api/llm/explain-uploaded-anomaly
Generate an evidence-grounded explanation for a selected anomaly. The backend reads the record and uses the configured `LLM_API_KEY`; credentials are never sent to the frontend.
- **Body**: `{ "dataset_id": "...", "row_id": 12, "threshold": 0.95 }`
- **Response**: explanation status, generated text, and the evidence used; when the LLM is not configured, returns `not_configured`.

---

## Image Analysis

### POST /api/image/analyze
Run image anomaly detection.
- **Body**: { dataset_id, model_name, params: {...} }
- **Response**: analysis_id, status (background job)

### GET /api/image/results/{analysis_id}
Get paginated image analysis results.
- **Query**: page, page_size, filter (normal/anomaly)
- **Response**: array of { record_id, prediction, anomaly_score, classification, localization_url, gradcam_url }

### GET /api/image/results/{analysis_id}/{record_id}
Get single image result detail.

---

## Sensor Analysis

### POST /api/sensor/analyze
Run sensor anomaly detection.
- **Body**: { dataset_id, model_name, sensor_columns: [...], params: {...} }

### GET /api/sensor/results/{analysis_id}
Get paginated sensor results.

### GET /api/sensor/results/{analysis_id}/timeseries
Get time-series data for charting.
- **Query**: machine_id (optional), sensor_column (optional)

---

## Text Analysis

### POST /api/text/analyze
Run text analysis (embeddings, classification, NER).
- **Body**: { dataset_id, model_name, text_column, params }

### GET /api/text/results/{analysis_id}
Get paginated text results with entities.

### GET /api/text/results/{analysis_id}/entities
Get all extracted entities.

### POST /api/text/search
Semantic search across text records.
- **Body**: { query, top_k }
- **Response**: array of { record_id, text, score }

---

## Multimodal Analysis

### POST /api/multimodal/analyze
Run multimodal matching and fusion.
- **Body**: { image_dataset_id, sensor_dataset_id, text_dataset_id, matching_strategy, fusion_method, params }
- **Response**: analysis_id, matching_report

### GET /api/multimodal/results/{analysis_id}
Get matching report and fusion results.

---

## Knowledge Graph

### POST /api/graph/build
Build knowledge graph from analysis results.
- **Body**: { analysis_id }
- **Response**: graph_id, n_nodes, n_edges

### GET /api/graph/{analysis_id}
Get full graph in Cytoscape.js element format.
- **Response**: { nodes: [...], edges: [...] }

### GET /api/graph/{analysis_id}/nodes
Paginated nodes with details.

### GET /api/graph/{analysis_id}/edges
Paginated edges with details.

### GET /api/graph/{analysis_id}/paths
Evidence paths from root causes to evidence nodes.

### GET /api/graph/{analysis_id}/analytics
Graph analytics metrics (centrality, components, communities).

### GET /api/graph/{analysis_id}/export
Export graph.
- **Query**: format (json/png)

---

## GNN

### POST /api/gnn/train
Train a GNN model on the graph.
- **Body**: { analysis_id, model_name (gcn/sage/gat), epochs, lr, hidden_dim }
- **Response**: model_id, training history

### GET /api/gnn/models
List available and trained GNN models.

---

## Root-Cause Analysis

### POST /api/root-cause/rank
Rank root-cause candidates.
- **Body**: { analysis_id, model_name (or "exploratory") }
- **Response**: ranked candidates with scores, supporting nodes, evidence paths

### GET /api/root-cause/{analysis_id}
Get root-cause ranking results.

---

## Explainability

### POST /api/explain/image
Generate image explanation (Grad-CAM / localization).
- **Body**: { model_id, record_id }

### POST /api/explain/sensor
Generate sensor explanation (SHAP / Integrated Gradients).
- **Body**: { model_id, record_id }

### POST /api/explain/text
Generate text explanation (token attribution).
- **Body**: { model_id, record_id }

### POST /api/explain/graph
Generate graph explanation (GNNExplainer).
- **Body**: { model_id, node_id }

---

## RAG

### POST /api/rag/ingest
Upload and ingest technical documents.
- **Content-Type**: multipart/form-data
- **Body**: files, chunk_size, chunk_overlap

### POST /api/rag/retrieve
Semantic search across ingested documents.
- **Body**: { query, top_k, filter_document_id (optional) }
- **Response**: array of { text, document_title, page, section, source_file, relevance_score }

### GET /api/rag/documents
List ingested documents.

### DELETE /api/rag/documents/{document_id}
Delete document and its chunks.

---

## LLM

### POST /api/llm/explain
Generate evidence-grounded explanation.
- **Body**: { analysis_id, include_image_evidence, include_sensor_evidence, include_text_evidence, include_graph_paths, include_rag_passages }
- **Response**: structured explanation (11 sections) with evidence separation labels

---

## Evaluation

### POST /api/evaluation/run
Run an evaluation experiment.
- **Body**: { experiment_type, dataset_ids, model_name, split_method, split_ratio, params }
- **Response**: experiment_id, status

### GET /api/evaluation
List all experiments.

### GET /api/evaluation/{experiment_id}
Get experiment detail with metrics, confusion matrix, training history.

### GET /api/evaluation/compare
Compare multiple experiments.
- **Query**: ids (comma-separated)

---

## Reports

### POST /api/reports/generate
Generate a report.
- **Body**: { report_type, analysis_id, format (pdf/csv) }
- **Response**: report_id

### GET /api/reports/{report_id}
Download report file.

### GET /api/reports
List all generated reports.
