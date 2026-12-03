# Requirements — Industrial Text Analysis

## Overview
Analyse user-uploaded industrial maintenance text (work orders, fault descriptions, inspection notes) using transformer embeddings, entity extraction (NER), optional classification, and semantic search.

## Current State
- Service `app/services/text_service.py`: stub ⚠️
- ML modules `app/ml/text/embedding.py`, `app/ml/text/ner.py`: stubs ⚠️
- API `/api/text/analyze`: wired ⚠️, `/api/text/search`: wired ⚠️
- Frontend `TextAnalysis.tsx`: empty state ❌

## Requirements

### REQ-TXT-01: Supported Input
- Tabular: CSV, XLSX, JSON with one or more free-text columns mapped to: `maintenance_description`, `fault_description`, `maintenance_action`.
- Plain text: TXT files (each non-empty line = one record).
- DOCX: each paragraph = one record.
- PDF: extracted lines.

### REQ-TXT-02: Text Preprocessing
- Strip leading/trailing whitespace.
- Normalize Unicode (NFKC).
- Filter empty records.
- Concatenate multiple mapped text columns per row (space-separated).

### REQ-TXT-03: Embeddings
- Model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim).
- Fallback when not installed: hash-based BOW (clearly labeled as fallback in response).
- Embeddings stored as raw bytes (numpy `.tobytes()`) in `text_embeddings` in-memory dict; not stored in DB.
- Embeddings used for: semantic search, similarity, fusion.

### REQ-TXT-04: Entity Extraction (NER)
- Strategy: hybrid rule-based (domain regex) + transformer NER (`dslim/bert-base-NER`).
- Entity types: `machine`, `component`, `fault`, `symptom`, `failure_mode`, `maintenance_action`, `possible_cause`.
- Stored in `text_entities` table per `text_record_id`.
- Fields: entity_type, entity_text, span_start, span_end, confidence.
- Transformer NER is lazy-loaded; regex patterns always run.

### REQ-TXT-05: Classification (optional, when label column mapped)
- If `anomaly_label` or `root_cause_label` is mapped: train Logistic Regression on embeddings.
- Cross-validation F1 stored in ModelRun.metrics.
- Prediction stored in TextRecord (future extension).

### REQ-TXT-06: Semantic Search
- Query → embed → cosine similarity against all text records for a dataset.
- Return top-K records (configurable, default 5) with score ≥ 0.1.
- POST /api/text/search: `{ query, top_k, dataset_id }`

### REQ-TXT-07: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/text/analyze | Run analysis (embed, NER, classify if labels) |
| GET | /api/text/results/{analysis_id} | Paginated results with entities |
| GET | /api/text/results/{analysis_id}/entities | All extracted entities |
| POST | /api/text/search | Semantic search |

### REQ-TXT-08: Frontend
- Dataset selector (text datasets only).
- Run button with progress.
- Results: text cards with entity highlights, record ID.
- Entity tag colors by type (machine=blue, fault=red, symptom=orange, etc.).
- Semantic search bar.
- Empty state.

## Acceptance Criteria
- Text analysis runs on ≥1 uploaded text record.
- Every TextRecord has source_record_id.
- Every TextEntity has text_record_id, entity_type, entity_text.
- Semantic search returns non-empty results for a matching query.
- No entities invented — all extracted from actual uploaded text.
