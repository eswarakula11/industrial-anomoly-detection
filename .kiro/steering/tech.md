# Technology Stack Steering

## Actual Installed Versions (from requirements.txt and package.json)

### Backend Python
| Package | Pinned Version | Role |
|---------|---------------|------|
| fastapi | 0.115.0 | Web framework |
| uvicorn[standard] | 0.30.6 | ASGI server |
| pydantic | 2.9.2 | Data validation |
| pydantic-settings | 2.5.2 | Settings from .env |
| python-multipart | 0.0.12 | File upload support |
| SQLAlchemy | 2.0.35 | ORM |
| psycopg2-binary | 2.9.9 | PostgreSQL driver (production) |
| alembic | 1.13.3 | Migrations |
| pandas | 2.2.3 | Data processing |
| numpy | 1.26.4 | Numerical computing |
| openpyxl | 3.1.5 | Excel file support |
| python-docx | 1.1.2 | DOCX extraction |
| pdfplumber | 0.11.4 | PDF extraction |
| Pillow | 10.4.0 | Image loading |
| opencv-python-headless | 4.10.0.84 | Image processing |
| scikit-learn | 1.5.2 | Classical ML (IF, SVM, RF) |
| torch | 2.4.1 | Deep learning |
| torchvision | 0.19.1 | CNN models, transforms |
| transformers | 4.45.0 | BERT, ViT models |
| sentence-transformers | 3.1.1 | Text embeddings |
| torch-geometric | 2.5.3 | GNN (GCN, GraphSAGE, GAT) |
| faiss-cpu | 1.8.0.post1 | Vector similarity search |
| shap | 0.46.0 | Sensor feature attribution |
| captum | 0.7.0 | Integrated Gradients, token attribution |
| reportlab | 4.2.5 | PDF report generation |
| openai | 1.51.0 | LLM client (OpenAI-compatible) |
| python-dotenv | 1.0.1 | .env file loading |
| httpx | 0.27.2 | HTTP client |

### Frontend JavaScript
| Package | Version | Role |
|---------|---------|------|
| react | 18.3.x | UI framework |
| typescript | 5.6.x | Type safety |
| vite | 5.4.x | Build tool / dev server |
| tailwindcss | 3.4.x | CSS utility framework |
| react-router-dom | 6.26.x | Client-side routing |
| cytoscape | 3.30.x | Graph visualization (PRIMARY) |
| react-cytoscapejs | 2.0.x | React wrapper for Cytoscape |
| cytoscape-cose-bilkent | 4.1.x | COSE layout plugin |
| recharts | 2.12.x | Charts (time series, metrics) |
| lucide-react | 0.446.x | Icon system |
| zustand | 4.5.x | Global state management |
| axios | 1.7.x | HTTP client |
| vitest | 2.1.x | Frontend test runner |

## Database Strategy
- **Development default**: SQLite via `sqlite:///./industrial_ai.db` — no setup required, auto-created on first run.
- **Production target**: PostgreSQL 15+.
- **Compatibility layer**: `GUID` TypeDecorator in `app/db/guid_type.py` handles UUID as VARCHAR(36) on SQLite and native UUID on PostgreSQL.
- Override with `DATABASE_URL=postgresql://...` in `backend/.env`.

## Key Architectural Rules
1. All ML imports are **lazy** — imported inside functions, not at module top-level. The server must start even if PyTorch, torchvision, or sentence-transformers are not installed.
2. All API responses use the envelope: `{ "status": "ok|error", "data": ..., "error": ... }`.
3. LLM API keys are stored in environment variables only — never in code, never sent to the frontend.
4. FAISS index is persisted to disk on every document ingest and reloaded on startup.

## What Is NOT Used
- No Redis, no Celery (FastAPI BackgroundTasks for long-running jobs instead).
- No React Flow (Cytoscape.js covers all graph visualization needs).
- No LangChain (direct OpenAI client with custom prompts).
- No TypeORM or Prisma (SQLAlchemy 2.0 with custom GUID type).

## Code Style Targets
- Python: `ruff` for linting, `black` for formatting (line-length=100), type hints required on all functions.
- TypeScript: `eslint`, strict mode enabled, no `any` except at API boundaries.
- All test assertions must be on real computed values, never on fabricated expected outputs.
