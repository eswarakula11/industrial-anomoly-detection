# Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React)                          │
│  ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌───────────────────┐ │
│  │Dashboard │ │ Datasets  │ │ Analysis │ │ Knowledge Graph    │ │
│  │          │ │ Mgmt      │ │ Pages    │ │ Explorer (Cytoscape)│ │
│  └──────────┘ └───────────┘ └──────────┘ └───────────────────┘ │
│  ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌───────────────────┐ │
│  │Root Cause│ │ Explain   │ │ RAG/LLM  │ │ Eval/Reports      │ │
│  └──────────┘ └───────────┘ └──────────┘ └───────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              │ REST API
┌─────────────────────────────────────────────────────────────────┐
│                      Backend (FastAPI)                           │
│  ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌───────────────────┐ │
│  │ Dataset  │ │ Image     │ │ Sensor   │ │ Text Analysis     │ │
│  │ Service  │ │ Service   │ │ Service  │ │ Service            │ │
│  └──────────┘ └───────────┘ └──────────┘ └───────────────────┘ │
│  ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌───────────────────┐ │
│  │ Fusion   │ │ Graph     │ │ GNN      │ │ Explainability     │ │
│  │ Service  │ │ Service   │ │ Service  │ │ Service            │ │
│  └──────────┘ └───────────┘ └──────────┘ └───────────────────┘ │
│  ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌───────────────────┐ │
│  │ RAG     │ │ LLM       │ │ Eval     │ │ Reports            │ │
│  │ Service  │ │ Service   │ │ Service  │ │ Service            │ │
│  └──────────┘ └───────────┘ └──────────┘ └───────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
        │                    │                    │
┌───────┴──────┐    ┌────────┴───────┐   ┌───────┴──────────┐
│  PostgreSQL  │    │  ML Pipelines   │   │  FAISS Vector DB  │
│  (all data)  │    │  (PyTorch, PyG) │   │  (RAG embeddings) │
└──────────────┘    └────────────────┘   └────────────────────┘
```

## Data Pipeline

```
USER UPLOADS
  │
  ├── Image files ──→ Auto-inspect ──→ Column mapping ──→ Image analysis
  ├── Sensor files ──→ Auto-inspect ──→ Column mapping ──→ Sensor analysis
  └── Text files ────→ Auto-inspect ──→ Column mapping ──→ Text analysis
  │
  ▼
MULTIMODAL MATCHING (by Machine ID / Inspection ID / timestamp)
  │
  ▼
FEATURE FUSION (early / late / attention)
  │
  ▼
KNOWLEDGE GRAPH CONSTRUCTION (nodes + edges with provenance)
  │
  ▼
GNN ROOT-CAUSE RANKING (GCN / GraphSAGE / GAT / exploratory)
  │
  ▼
INTERACTIVE GRAPH VISUALIZATION (Cytoscape.js)
  │
  ▼
EXPLAINABILITY (Grad-CAM / SHAP / Integrated Gradients / GNNExplainer)
  │
  ▼
RAG RETRIEVAL (FAISS semantic search on technical docs)
  │
  ▼
LLM EXPLANATION (evidence-grounded, 11 sections)
  │
  ▼
REPORT GENERATION (PDF / CSV)
```

## Key Architectural Decisions

### Dataset-Independent Design
- No dataset-specific assumptions. Schema inspection + user column mapping handles any dataset.
- Column suggestion heuristics are labeled as "suggested" — user must confirm.

### Data Integrity
- Verification status on every graph element: verified / inferred / hypothetical.
- Root-cause candidates always labeled "possible" unless confirmed by physical evidence.
- Metrics only from actual experiments. No fabricated results.

### Evidence-Based Pipeline
- Every prediction, entity, and graph element carries source record ID, dataset, file, and timestamp.
- LLM receives actual evidence only; prompt explicitly forbids fabrication.

### Modularity
- Each module (image, sensor, text, fusion, graph, gnn, xai, rag, llm, eval, reports) is independent.
- Services are testable in isolation.
- API routes map 1:1 to services.

### Background Processing
- Long-running tasks (training, analysis of large datasets) run as background jobs.
- Progress tracking via polling or WebSocket (future).

## Scalability Considerations
- FAISS flat index handles ~100k chunks. Switch to IVF for larger corpora.
- PostgreSQL with proper indexing handles ~1M records per table.
- Cytoscape.js performs well up to ~5000 nodes. Use filtering for larger graphs.
- Model inference batched for efficiency.
