# Design — Project Foundation

## Architecture Diagram

```
Browser (http://localhost:5173)
  │  React 18 + TypeScript + Vite
  │  Tailwind CSS, Cytoscape.js, Recharts, Lucide, Zustand
  │
  │  /api/* proxied by Vite dev server
  ▼
FastAPI (http://127.0.0.1:8000)
  │  CORS → allows localhost:5173
  │  14 API routers under prefix /api
  │  StandardEnvelope middleware
  │  AppError exception handlers
  │  /uploads static files served
  │
  ├── SQLAlchemy engine ────────────► SQLite (dev)  or  PostgreSQL (prod)
  │   24 table models, GUID type               ▲ DATABASE_URL in .env
  │
  ├── ML services (lazy imports)
  │   PyTorch / torchvision / sentence-transformers / PyG / SHAP / Captum
  │   Loaded only when first analysis request arrives
  │
  ├── RAG pipeline
  │   FAISS index (persisted to uploads/faiss_index/)
  │   sentence-transformers/all-MiniLM-L6-v2
  │
  └── LLM client (openai-compatible)
      API key from environment, never in code
```

## Database Design Decisions

### GUID Type
```python
# app/db/guid_type.py
class GUID(types.TypeDecorator):
    impl = types.String(36)
    # SQLite → VARCHAR(36)
    # PostgreSQL → native UUID
```
All primary and foreign key columns use `GUID`. Default value: `new_uuid()` → `str(uuid.uuid4())`.

### Dual-Engine Session
```python
# app/db/session.py
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(url, connect_args={"check_same_thread": False})
    # WAL mode pragma applied on connect
else:
    engine = create_engine(url, pool_size=5, max_overflow=10)
```

### Auto-Migration
`init_db()` calls `Base.metadata.create_all(engine)` — safe to call multiple times (only creates missing tables). Does not run Alembic migrations. For production schema changes, generate an Alembic revision.

## Response Envelope
```python
# app/core/errors.py
def create_response(data):
    return {"status": "ok", "data": data, "error": None}

# Error format:
{
    "status": "error",
    "data": None,
    "error": {"code": "NOT_FOUND", "message": "...", "details": []}
}
```

## Frontend Router Layout
```
App.tsx
└── <Layout />   (sidebar + header + <Outlet />)
    ├── /                    → Dashboard.tsx
    ├── /datasets            → DatasetManagement.tsx
    ├── /image-detection     → ImageAnomalyDetection.tsx
    ├── /sensor-analysis     → SensorAnalysis.tsx
    ├── /text-analysis       → TextAnalysis.tsx
    ├── /multimodal          → MultimodalAnalysis.tsx
    ├── /knowledge-graph     → KnowledgeGraphExplorer.tsx
    ├── /root-cause          → RootCauseAnalysis.tsx
    ├── /explainability      → Explainability.tsx
    ├── /rag                 → RagKnowledgeBase.tsx
    ├── /llm-assistant       → LlmAssistant.tsx
    ├── /model-training      → ModelTraining.tsx
    ├── /evaluation          → ModelEvaluation.tsx
    ├── /experiments         → ExperimentComparison.tsx
    ├── /reports             → Reports.tsx
    └── /settings            → Settings.tsx
```

## API Router Registration
```python
# app/api/v1/__init__.py
api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(datasets.router, prefix="/datasets")
api_router.include_router(image.router, prefix="/image")
# ... 11 more
```

## Key File Roles
| File | Role |
|------|------|
| `app/main.py` | App factory, lifespan, CORS, error handlers, static mount |
| `app/core/config.py` | All settings via pydantic-settings, loaded from .env |
| `app/core/errors.py` | AppError, NotFoundError, FileUploadError, create_response() |
| `app/db/session.py` | Dual-engine, get_db(), init_db() |
| `app/db/guid_type.py` | GUID TypeDecorator + new_uuid() |
| `app/db/models/*.py` | 24 SQLAlchemy models across 7 files |
| `frontend/src/services/api.ts` | Typed axios client wrapping all API calls |
| `frontend/src/stores/appStore.ts` | Zustand store (datasets, sidebar, backend status) |
| `frontend/src/types/index.ts` | Shared TypeScript interfaces |
