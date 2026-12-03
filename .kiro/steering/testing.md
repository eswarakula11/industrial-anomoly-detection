# Testing Steering

## Backend Testing Framework
- **pytest** with `httpx.TestClient` (FastAPI test client).
- Test database: SQLite in-memory (`sqlite:///:memory:`) or temporary file — never the production `industrial_ai.db`.
- All tests must set up and tear down their own data. No test may depend on another test's side effects.
- Run: `cd backend && pytest tests/ -v`

## Frontend Testing Framework
- **vitest** + **@testing-library/react**.
- API calls mocked with `vi.mock('../services/api')` or `msw` (Mock Service Worker).
- Run: `cd frontend && npm run test`

## What Tests Are Required (by phase)

### Phase 2 — Foundation
- Backend: health endpoint returns `{ "status": "ok" }`.
- Backend: all 24 DB tables exist after `init_db()`.
- Backend: 404 response for unknown route uses error envelope format.

### Phase 3 — Dataset Management
- Upload CSV → returns dataset_id, files saved to disk, columns stored in DB.
- Upload image file → file saved, inspect returns width/height.
- Upload unsupported extension → returns 400 with clear error.
- Column mapping save → status changes to "mapped".
- Column mapping save with `"none"` value → that role is not stored.
- Re-inspect → columns re-populated, old columns removed.
- Delete dataset → DB records removed, files removed from disk.
- Empty dataset list → returns `{ "data": [] }` not an error.

### Phase 4 — Image Detection
- Preprocessing: `ImagePreprocessor.preprocess()` returns tensor of correct shape `(3, 224, 224)`.
- PatchCore `fit()` with 5 images → memory bank has shape `(n_patches, 512)`.
- PatchCore `predict()` → returns scores array of length == batch size, all in [0, 1].
- Grad-CAM `generate()` → returns numpy array of shape `(H, W)`, all values in [0, 1].
- image API `/api/image/analyze` with valid dataset_id → returns `{ "analysis_id": "...", "status": "completed" }`.

### Phase 5 — Sensor Detection
- Temporal detection: dataset with datetime column → `has_temporal=True`.
- Temporal detection: dataset without datetime → `has_temporal=False`.
- IsolationForest: `predict()` → scores array length == len(X), all in [0, 1].
- Autoencoder: `fit()` → history list non-empty.
- Sensor API `/api/sensor/analyze` with valid dataset_id → returns `{ "analysis_id": "...", "status": "completed" }`.

### Phase 6 — Text Analysis
- `TextEmbeddingModel.encode(["hello", "world"])` → shape `(2, 384)`.
- NER extraction on known text → returns at least one entity of correct type.
- Semantic search with query → returns list with `score` field in [0, 1].
- Text API `/api/text/analyze` → returns `{ "n_records": N }`.

### Phase 7 — Multimodal Fusion
- Matching: two records with same `inspection_id` → one matched group, zero unmatched.
- Matching: two records with no shared IDs, no timestamps → zero matched, two unmatched.
- Matching report contains `total_matched_groups`, `total_unmatched`, `data_quality_warnings`.
- Fusion with early method on matched group → fused representation has combined dimensions.

### Phase 8 — Knowledge Graph
- `build_graph()` on sensor analysis results → creates `machine` and `anomaly` nodes.
- Every created node has non-null `verification_status`.
- Every created edge has non-null `evidence`.
- Graph Cytoscape serialization → each node has `data.id`, `data.type`, `data.label`.
- `/api/graph/{id}/analytics` → returns `degree_centrality` dict.
- Export endpoint → returns `{ "nodes": [...], "edges": [...] }`.
- Frontend: Cytoscape canvas renders without console errors.
- Frontend: selecting a node opens detail panel with at least 5 fields.

### Phase 9 — GNN Root-Cause
- Exploratory ranking on graph with ≥ 2 machine nodes → returns ranked list with scores.
- Every candidate has `supervision_type` = "exploratory" or "trained".
- Every candidate has `verification_status` = "hypothetical".
- Confirm endpoint with evidence text → sets `verification_status` = "confirmed".
- Confirm endpoint with empty evidence text → returns 422 error.
- RootCauseConfirmation row created in DB on successful confirmation.

### Phase 10 — Explainability
- Grad-CAM on a known test image + CNN model → heatmap PNG created on disk.
- SHAP for IsolationForest → returns feature attribution dict with correct feature names.
- GNNExplainer on toy graph → returns non-empty node_mask and edge_mask.
- Incompatible XAI request (Grad-CAM on LSTM model) → returns clear error, not a crash.

### Phase 11 — RAG / LLM
- Ingest one TXT file → `n_chunks` > 0 stored in DB.
- Retrieve with query string → returns list with `text`, `document_title`, `relevance_score`.
- Retrieve when no documents ingested → returns empty list, not an error.
- LLM endpoint with no API key configured → returns `{ "status": "not_configured" }`.
- Explanation stored with non-null `source_record_ids` and `evidence_summary`.

### Phase 12 — Evaluation / Reports
- Evaluation run with labeled sensor data → `metrics.f1` is a float in [0, 1].
- Evaluation with no labeled data → `metrics.message` explains why metrics unavailable.
- CSV report generation → file exists on disk, header row present.
- PDF report generation → file exists on disk.
- List reports endpoint → returns saved reports only (no fabricated entries).

## What NOT to Assert
- Do NOT assert specific metric values (accuracy = 0.95, etc.) — values vary by data.
- Do NOT assert model weight file contents.
- Do NOT create fake industrial data to test analysis pipelines — use minimal synthetic fixtures that are clearly labeled as test fixtures (e.g., `test_image_3x3.png`, `test_sensor_5rows.csv`).

## Fixture Rules
- Test fixtures must be minimal (e.g., 5 rows of sensor data, 3×3 pixel test image).
- Fixture files live in `backend/tests/fixtures/`.
- Fixture data must be obviously artificial — never copy-pasted real industrial data.

## Coverage Target
- Backend core services (dataset_inspection, graph_service, sensor detectors, RAG ingest): ≥ 70%.
- Frontend components (Dashboard, DatasetManagement, GraphExplorer): ≥ 60% statement coverage.
