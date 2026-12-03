# Requirements — Project Foundation

## Overview
The project foundation establishes the full-stack skeleton: FastAPI backend with SQLite/PostgreSQL dual support, 24 SQLAlchemy models, 14 API route modules, React 18 frontend with 16 routes, and Docker infrastructure. The foundation is already partially implemented — this spec records what must be complete and verified before Phase 2 work begins.

## Current Implementation State
- FastAPI app starts cleanly ✅
- SQLite auto-created on startup ✅
- 24 DB models defined ✅
- All 14 API routers registered ✅
- 16 frontend routes render ✅
- Dataset upload + inspect + map: working ✅
- Dashboard + DatasetManagement pages: working ✅
- 14 other frontend pages: empty-state stubs ✅
- Cytoscape.js graph component: NOT YET BUILT ❌
- Backend test coverage: 1 test only ❌

## Requirements

### REQ-PF-01: Backend Application
- FastAPI app starts without any ML libraries installed (lazy imports enforced).
- Startup sequence: setup_logging → makedirs (uploads, faiss_index) → init_db() → mount /uploads static.
- CORS configured to allow `http://localhost:5173` and `http://localhost:3000`.
- All responses use envelope: `{ "status": "ok|error", "data": ..., "error": { "code", "message", "details" } }`.
- Health endpoint `GET /api/health` returns 200 with `{ "status": "healthy" }`.

### REQ-PF-02: Database
- 24 tables created automatically via `init_db()` using SQLAlchemy `create_all`.
- GUID TypeDecorator handles UUID as VARCHAR(36) on SQLite, native UUID on PostgreSQL.
- `verification_status` columns: String(50), values constrained to `('verified','inferred','hypothetical','confirmed')`.
- All analysis tables carry: `source_record_id`, `source_dataset_id`, `source_file`, `verification_status`.
- Switch to PostgreSQL by setting `DATABASE_URL=postgresql://...` in `backend/.env`.

**Tables (24):**
| Group | Tables |
|-------|--------|
| Ingestion (4) | datasets, dataset_files, dataset_columns, dataset_mappings |
| Entities (4) | machines, components, sensors, inspections |
| Records (4) | image_records, sensor_records, text_records, text_entities |
| Analysis (5) | anomalies, graph_nodes, graph_edges, root_cause_candidates, root_cause_confirmations |
| ML tracking (2) | model_runs, experiments |
| RAG/LLM (4) | documents, document_chunks, retrieval_results, explanations |
| Output (1) | reports |

### REQ-PF-03: API Router Structure
14 route modules under `/api` prefix, each in its own file:
`health, datasets, image, sensor, text, multimodal, graph, root_cause, gnn, explain, rag, llm, evaluation, reports`

Unimplemented modules return a stub response identifying themselves and the phase they belong to — not a 404 or crash.

### REQ-PF-04: Frontend
- React 18 + TypeScript + Vite, Tailwind CSS, React Router.
- 16 routes, all rendering (14 as empty-state stubs initially).
- Sidebar navigation links all 16 pages.
- API proxy: Vite proxies `/api/*` to `http://localhost:8000`.
- Zustand store: datasets cache, sidebar collapsed state, backend online indicator.
- Typed API client in `src/services/api.ts`.

### REQ-PF-05: Infrastructure
- `docker-compose.yml` defines: db (PostgreSQL 15), backend (uvicorn), frontend (vite dev).
- `backend/.env.example` documents all configurable settings.
- `backend/Dockerfile` and `frontend/Dockerfile` present.

## Acceptance Criteria
- `GET /api/health` → 200 `{"status":"ok","data":{"status":"healthy"}}`
- All 24 tables present in SQLite DB after cold start.
- Frontend: `npm run dev`, navigate to all 16 routes without JS errors.
- Backend syntax check: `python -c "import app.main"` succeeds without ML libs installed.
- `docker-compose up` starts all three services.
