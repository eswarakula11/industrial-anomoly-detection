# Multimodal Industrial Anomaly Detection & Explainable Root-Cause Analysis

A full-stack industrial AI web application that integrates image, sensor, and text anomaly detection, constructs an industrial knowledge graph, applies Graph Neural Networks for root-cause ranking, and generates evidence-grounded explanations using RAG and LLMs.

## Features

- **Firebase authentication**: Google sign-in, protected frontend routes, and Firebase ID-token verification for backend API and uploaded-file requests.
- **Dataset-independent upload**: Upload your own image, sensor, and text data. The system auto-inspects schemas and lets you map columns.
- **Uploaded-data anomaly dashboard**: Dynamically identify numerical sensor columns, configure operating limits and Z-score/IQR/multivariate sensitivity, score uploaded records against similar KNN graph neighbors, and inspect potential anomalies with feature-specific reasons. This workflow uses no model training or fabricated evaluation metrics.
- **Image anomaly detection**: CNN, ResNet, EfficientNet, ViT, PatchCore with Grad-CAM explanations.
- **Sensor anomaly detection**: Isolation Forest, One-Class SVM, Autoencoder, Random Forest, LSTM, GRU with SHAP explanations.
- **Industrial text analysis**: BERT embeddings, entity extraction, semantic search, classification.
- **Multimodal fusion**: Early, late, and attention-based fusion — only for genuinely matched records.
- **Knowledge graph**: Typed nodes and edges with full provenance, verification status, and confidence.
- **Interactive graph visualization**: Cytoscape.js with zoom, pan, filter, search, path highlighting, and export.
- **GNN root-cause ranking**: GCN, GraphSAGE, GAT via PyTorch Geometric; exploratory baseline when no supervision.
- **Explainable AI**: Grad-CAM, SHAP, Integrated Gradients, GNNExplainer.
- **RAG knowledge base**: Upload technical documents, semantic retrieval with source citations.
- **LLM assistant**: Evidence-grounded explanations with 11 structured sections.
- **Model evaluation**: Comprehensive metrics, experiment tracking, comparison.
- **Report generation**: PDF and CSV exports.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Cytoscape.js |
| Backend | Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2.0 |
| Database | PostgreSQL 15+ |
| ML | PyTorch, Torchvision, Hugging Face Transformers, Scikit-learn, PyTorch Geometric |
| Vector DB | FAISS |
| XAI | Grad-CAM, SHAP, Captum (Integrated Gradients), GNNExplainer |
| Reports | reportlab (PDF), CSV |

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- PostgreSQL 15+ (or use Docker)

### Using Docker (recommended)
```bash
# Clone the repo, then:
docker-compose up -d
# Frontend: http://localhost:5173
# Backend: http://localhost:8000
# API docs: http://localhost:8000/docs
```

### Manual Setup

#### Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # Edit with your config
# Set up PostgreSQL and update DATABASE_URL
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

#### Frontend
```bash
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

#### Database
```bash
# Create PostgreSQL database
createdb industrial_ai
# Update DATABASE_URL in backend/.env
# Run migrations
cd backend && alembic upgrade head
```

## Project Structure
```
CAPSTONE1/
├── frontend/          # React + TypeScript + Vite
├── backend/           # Python + FastAPI
├── docker-compose.yml
├── .kiro/             # Kiro specs and steering
└── docs/              # Project documentation
```

## Data Formats

See [DATA_FORMAT_GUIDE.md](DATA_FORMAT_GUIDE.md) for supported file types and schema documentation.

## API Documentation

See [API_DOCUMENTATION.md](API_DOCUMENTATION.md) or visit `http://localhost:8000/docs` when the backend is running.

## Development Status

See [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md) for current implementation progress.

## License

This project is developed as a capstone project.
