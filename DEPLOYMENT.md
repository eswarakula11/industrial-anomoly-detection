# Deployment Guide

## Overview

The application consists of three main services:

| Service | Technology | Default Port |
|---------|-----------|-------------|
| Backend | FastAPI + Uvicorn | 8000 |
| Frontend | React (Nginx in production) | 80 / 5173 |
| Database | PostgreSQL 15 / SQLite | 5432 |

The backend and frontend can run independently. SQLite is used by default and requires no setup.

---

## Quick Start (Development)

```bash
# 1. Clone the repository
git clone <repo-url>
cd CAPSTONE1

# 2. Backend
cd backend
cp .env.example .env          # Edit .env with your settings
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

---

## Environment Variables

All configuration is via environment variables in `backend/.env`.

| Variable | Default | Required | Description |
|----------|---------|----------|-------------|
| `DATABASE_URL` | `sqlite:///./industrial_ai.db` | No | Database connection string |
| `DEBUG` | `false` | No | Enable debug mode |
| `UPLOAD_DIR` | `uploads` | No | Directory for uploaded files |
| `MAX_UPLOAD_SIZE_MB` | `500` | No | Maximum upload size |
| `CORS_ORIGINS` | `["http://localhost:5173"]` | No | Allowed frontend origins |
| `LLM_API_KEY` | _(empty)_ | No | OpenAI-compatible API key. Leave blank to disable LLM. |
| `LLM_MODEL` | `gpt-4o-mini` | No | LLM model name |
| `LLM_BASE_URL` | _(empty)_ | No | Custom API base URL |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | No | Embedding model |
| `RAG_CHUNK_SIZE` | `512` | No | Document chunk size (words) |
| `RAG_INDEX_PATH` | `uploads/faiss_index` | No | FAISS index storage path |
| `ML_DEVICE` | `auto` | No | ML device: auto / cpu / cuda |
| `ML_BATCH_SIZE` | `32` | No | Inference batch size |
| `ML_RANDOM_SEED` | `42` | No | Random seed for reproducibility |

**Security rule:** Never commit `.env` to version control. Use `.env.example` for templates.

---

## Docker Compose (Recommended)

```bash
# Copy and configure environment
cp backend/.env.example .env
# Edit .env with your POSTGRES_PASSWORD, LLM_API_KEY, etc.

# Start all services
docker compose up -d

# View logs
docker compose logs -f backend

# Stop
docker compose down
```

The Docker Compose setup:
- PostgreSQL 15 with health check
- Backend with auto-migration on startup
- Frontend served via Nginx with API proxying
- Persistent volumes for uploads and model checkpoints

### Environment variables for Docker Compose

Create a `.env` file at the project root (not `backend/.env`):

```env
POSTGRES_DB=industrial_ai
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password_here
DEBUG=false
LLM_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
BACKEND_PORT=8000
FRONTEND_PORT=80
```

---

## Production Deployment

### Database Migration

The application uses `init_db()` to auto-create all tables on startup. For PostgreSQL:

```bash
# Using Alembic (if migrations are needed)
cd backend
alembic upgrade head

# Or direct auto-create
python -c "from app.db.session import init_db; init_db()"
```

### Production Backend

```bash
# Multiple workers for production
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Production Frontend Build

```bash
cd frontend
npm run build
# Output in frontend/dist/ — serve with any static server or Nginx
```

### Health Checks

```bash
# Backend health
curl http://localhost:8000/api/health

# Readiness check (database connectivity)
curl http://localhost:8000/ready
```

---

## Optional Dependencies

| Feature | Required Package | Install Command |
|---------|-----------------|-----------------|
| Semantic retrieval | sentence-transformers | `pip install sentence-transformers` |
| Image ML (PatchCore, CNN) | torch, torchvision | `pip install torch torchvision` |
| GNN root-cause | torch-geometric | `pip install torch-geometric` |
| PDF parsing | pdfplumber | Included in requirements.txt |
| DOCX parsing | python-docx | Included in requirements.txt |
| PDF report generation | reportlab | Included in requirements.txt |
| Excel reports | openpyxl | Included in requirements.txt |

The application starts and runs without any of these installed — features degrade gracefully.

---

## Known Limitations

1. **ML libraries not installed in some environments**: torchvision, sentence-transformers, and torch-geometric are required for image ML, semantic search, and GNN training respectively. The app shows clear messages when unavailable.

2. **FAISS index is in-memory**: The FAISS index is rebuilt from DB embeddings on restart. For large document sets, this takes a few seconds on startup.

3. **LLM requires API key**: Without `LLM_API_KEY`, the LLM assistant returns `{"status": "not_configured"}` — no fabricated responses.

4. **SQLite for development only**: SQLite works for development and testing. Use PostgreSQL for production multi-user deployments.
