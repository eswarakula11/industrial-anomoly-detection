# Product Steering — Multimodal Industrial Anomaly Detection & Root-Cause Analysis

## Product Vision
A professional industrial AI web application that lets teams upload their own image, sensor, and text data, run real anomaly detection across all three modalities, fuse the results into an evidence-backed knowledge graph, rank possible root causes using Graph Neural Networks, and generate evidence-grounded explanations using RAG and LLMs.

## Core Principles

### 1. Dataset-Independent
The application must never be hardcoded to any specific dataset, dataset name, file path, column name, or schema. Every dataset comes from a user upload. The system auto-inspects the uploaded schema and presents heuristic suggestions for column roles — but the user must confirm or override every mapping before analysis runs.

### 2. Data Integrity First
- No synthetic data, no fabricated predictions, no fake metrics.
- Empty states when no data exists — never zero-filled charts that look like results.
- Every prediction, entity, graph node, graph edge, and explanation carries its source record ID, dataset, file, timestamp, and verification_status.
- Metrics only from actual completed experiments. Never display metrics for experiments that have not run.

### 3. Evidence-Based Root Cause
- Root-cause candidates start as `hypothetical` — they are ranked candidates, not confirmed causes.
- A candidate is upgraded to `confirmed` only when a user records physical or maintenance evidence.
- No automated process may confirm a root cause. The UI must clearly distinguish hypothetical (gold star, dotted border) from confirmed (green star, thick border).

### 4. Interactive Graph as a Primary Deliverable
- The knowledge graph built in Cytoscape.js is one of the most important outputs of the application.
- It must be fully interactive: zoom, pan, drag, search, filter, expand/collapse, highlight paths, export.
- It must be built entirely from actual uploaded data and model outputs — not a static demo.

### 5. Graceful Degradation
- The backend starts without PostgreSQL (SQLite fallback), without ML libraries (lazy imports), and without an LLM key.
- Missing ML libraries surface as clear error messages at analysis time, not at server startup.
- Missing LLM configuration shows "LLM not configured" state, not a crash.

## User Personas
| Persona | Primary use |
|---------|------------|
| Maintenance engineer | Upload sensor/text data, view anomaly detection, explore graph |
| Inspection technician | Upload images, view defect detection and Grad-CAM localization |
| Reliability engineer | Run root-cause analysis, confirm causes, generate reports |
| Data scientist | Train/evaluate models, compare experiments, inspect explainability |

## Non-Negotiable Constraints
- Users upload their own data. No datasets are bundled, downloaded, or generated.
- Multimodal fusion only for genuinely matched records — matched by shared IDs or timestamp proximity.
- GNN root-cause ranking uses exploratory baseline when no labels exist. Labeled and exploratory results are never mixed or misrepresented.
- LLM explanations built from actual evidence — the prompt explicitly forbids fabrication.
- All 24 database tables carry source_dataset_id, source_file, and verification_status.

## Success Definition
A user can upload their own CSV sensor data, PNG images, and maintenance text, and the system will: detect anomalies using real models, build a provenance-tracked knowledge graph, rank possible root causes, explain predictions with attribution maps, retrieve relevant technical documents, and produce a downloadable PDF report — all without any dataset-specific code change and with no fabricated results displayed at any point.
