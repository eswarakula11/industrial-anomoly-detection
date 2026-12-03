# Project Structure Steering

## Repository Layout (actual, as of Phase 1)

```
CAPSTONE1/
├── .kiro/
│   ├── steering/          7 steering files (authoritative rules)
│   └── specs/             11 module specs × (requirements + design + tasks)
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                  FastAPI app factory + lifespan
│   │   ├── core/
│   │   │   ├── config.py            pydantic-settings Settings class
│   │   │   ├── logging.py           structured logging setup
│   │   │   └── errors.py            AppError hierarchy + handlers + create_response()
│   │   ├── api/
│   │   │   ├── deps.py              get_db() dependency
│   │   │   └── v1/
│   │   │       ├── __init__.py      api_router aggregator (prefix="/api")
│   │   │       ├── health.py        GET /api/health
│   │   │       ├── datasets.py      FULL: upload, inspect, map, CRUD  ← IMPLEMENTED
│   │   │       ├── image.py         PARTIAL: endpoint wired, service stub
│   │   │       ├── sensor.py        PARTIAL: endpoint wired, service stub
│   │   │       ├── text.py          PARTIAL: endpoint wired, service stub
│   │   │       ├── multimodal.py    PARTIAL: endpoint wired, service stub
│   │   │       ├── graph.py         PARTIAL: endpoint wired, service stub
│   │   │       ├── root_cause.py    PARTIAL: endpoint wired, service stub
│   │   │       ├── gnn.py           STUB
│   │   │       ├── explain.py       STUB
│   │   │       ├── rag.py           PARTIAL: endpoint wired, service stub
│   │   │       ├── llm.py           STUB
│   │   │       ├── evaluation.py    STUB
│   │   │       └── reports.py       STUB
│   │   ├── db/
│   │   │   ├── base.py              DeclarativeBase
│   │   │   ├── session.py           SQLite/PG dual engine + init_db()
│   │   │   ├── guid_type.py         Cross-DB UUID type (VARCHAR/native UUID)
│   │   │   └── models/
│   │   │       ├── __init__.py      Imports all 24 models + all_models list
│   │   │       ├── dataset.py       Dataset, DatasetFile, DatasetColumn, DatasetMapping
│   │   │       ├── entity.py        Machine, Component, Sensor, Inspection
│   │   │       ├── records.py       ImageRecord, SensorRecord, TextRecord, TextEntity
│   │   │       ├── analysis.py      Anomaly, GraphNode, GraphEdge, RootCauseCandidate, RootCauseConfirmation
│   │   │       ├── ml.py            ModelRun, Experiment
│   │   │       ├── rag.py           Document, DocumentChunk, RetrievalResult
│   │   │       └── output.py        Explanation, Report
│   │   ├── models/                  Pydantic request/response schemas (to be populated)
│   │   ├── services/
│   │   │   ├── dataset_inspection.py  IMPLEMENTED: tabular/image/text inspection + heuristics
│   │   │   ├── image_service.py       STUB: model loading deferred
│   │   │   ├── sensor_service.py      STUB: model loading deferred
│   │   │   ├── text_service.py        STUB: model loading deferred
│   │   │   ├── multimodal_service.py  STUB
│   │   │   ├── graph_service.py       STUB: graph build outline present
│   │   │   ├── gnn_service.py         STUB
│   │   │   ├── explainability_service.py  STUB
│   │   │   ├── evaluation_service.py  STUB
│   │   │   └── report_service.py      STUB
│   │   ├── ml/
│   │   │   ├── image/               preprocessing.py, patchcore.py, cnn_classifier.py, grad_cam.py  ← STUBS with lazy imports
│   │   │   ├── sensor/              preprocessing.py, detectors.py  ← STUBS with lazy imports
│   │   │   └── text/                embedding.py, ner.py  ← STUBS with lazy imports
│   │   ├── rag/
│   │   │   └── rag_service.py       STUB: ingest/retrieve outlined
│   │   └── llm/
│   │       └── llm_service.py       STUB: generate_explanation outlined
│   ├── alembic/                     Migration config (env.py, script.py.mako)
│   ├── tests/
│   │   └── test_health.py           One test: health endpoint
│   ├── uploads/                     Runtime: uploaded files stored here
│   ├── industrial_ai.db             SQLite database (auto-created)
│   ├── requirements.txt             All pinned dependencies
│   ├── pyproject.toml               ruff + black + pytest config
│   ├── alembic.ini
│   ├── Dockerfile
│   └── .env.example
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx                  Router + 16 routes
│   │   ├── main.tsx                 ReactDOM render
│   │   ├── index.css                Tailwind base + scrollbar
│   │   ├── vite-env.d.ts
│   │   ├── components/
│   │   │   ├── layout/              Sidebar.tsx, Header.tsx, Layout.tsx  ← IMPLEMENTED
│   │   │   ├── ui/                  Card.tsx, Button.tsx, PageHeader.tsx  ← IMPLEMENTED
│   │   │   ├── graph/               (empty — to be implemented Phase 8)
│   │   │   └── empty-state/         EmptyState.tsx  ← IMPLEMENTED
│   │   ├── pages/
│   │   │   ├── Dashboard.tsx        IMPLEMENTED: live dataset counts
│   │   │   ├── DatasetManagement.tsx  IMPLEMENTED: upload, inspect, map
│   │   │   └── [14 others].tsx      STUBS: empty state with description
│   │   ├── services/
│   │   │   └── api.ts               IMPLEMENTED: typed axios client + dataset CRUD
│   │   ├── stores/
│   │   │   └── appStore.ts          Zustand: sidebar, datasets, backend status
│   │   └── types/
│   │       └── index.ts             TypeScript interfaces for all domain types
│   ├── package.json
│   ├── tailwind.config.js
│   ├── vite.config.ts               Proxy /api → localhost:8000
│   ├── tsconfig.json
│   ├── Dockerfile
│   └── postcss.config.js
│
├── docker-compose.yml               PostgreSQL + backend + frontend services
├── README.md
├── ARCHITECTURE.md
├── DATA_FORMAT_GUIDE.md
├── MODEL_DOCUMENTATION.md
├── GRAPH_ARCHITECTURE.md
├── EXPERIMENT_PLAN.md
├── API_DOCUMENTATION.md
└── DEVELOPMENT_STATUS.md
```

## Naming Conventions
- Python files: `snake_case`. Python classes: `PascalCase`. Functions: `snake_case`.
- TypeScript components: `PascalCase.tsx`. Hooks: `use_name.ts`. Services: `camelCase.ts`.
- API routes: kebab-case (`/api/root-cause`). DB tables: snake_case plural (`root_cause_candidates`).
- Graph node types: `snake_case` strings stored in DB (`root_cause_candidate`). Displayed in UI as human-readable labels.

## What Is Implemented vs Stubbed

| Area | Status | Notes |
|------|--------|-------|
| FastAPI + DB init | ✅ Working | SQLite auto-created, tables auto-migrated |
| 24 DB table models | ✅ Defined | All models present, GUID type handles SQLite/PG |
| Dataset upload + inspect | ✅ Working | Files saved, schema inspected, columns stored |
| Column mapping API | ✅ Working | Roles saved, status→"mapped" |
| Frontend routing 16 pages | ✅ Working | All routes render (14 are empty-state stubs) |
| Dashboard + Dataset Mgmt UI | ✅ Working | Live data from API |
| Image ML pipeline | ⚠️ Stub | Service file exists, lazy imports, not callable end-to-end |
| Sensor ML pipeline | ⚠️ Stub | Service file exists, lazy imports, not callable end-to-end |
| Text NLP pipeline | ⚠️ Stub | Service file exists, lazy imports, not callable end-to-end |
| Multimodal matching | ⚠️ Stub | Service file exists, logic outlined |
| Graph service | ⚠️ Stub | build_graph outlined but UUID-string issue needs fix |
| GNN service | ⚠️ Stub | Functions outlined, PyG not integrated |
| Explainability | ⚠️ Stub | Dispatch functions present, XAI not integrated |
| RAG service | ⚠️ Stub | FAISS + ingest outlined, not tested |
| LLM service | ⚠️ Stub | Prompt builder outlined, not tested |
| Evaluation + Reports | ⚠️ Stub | DB models exist, services outlined |
| Cytoscape.js graph UI | ❌ Missing | `components/graph/` directory empty |
| Backend tests | ⚠️ 1 test | Only health endpoint tested |
| Frontend tests | ❌ None | vitest configured, no test files |
