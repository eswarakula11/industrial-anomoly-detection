# Requirements — Knowledge Graph

## Overview
Build a typed knowledge graph from actual analysis results, with full provenance on every node and edge. Visualize it interactively with Cytoscape.js. This is a mandatory primary deliverable.

## Current State
- Service `app/services/graph_service.py`: outline present, UUID-string bug ⚠️
- API endpoints wired ⚠️
- Frontend `KnowledgeGraphExplorer.tsx`: empty state ❌
- Frontend `components/graph/` directory: empty ❌ — Cytoscape component not built

## Requirements

### REQ-KG-01: Node Types (Canonical)
Use exactly these `type` string values everywhere (DB, API, UI):
`machine`, `component`, `sensor`, `image_inspection`, `text_report`, `anomaly`, `symptom`, `defect`, `failure_mode`, `root_cause_candidate`, `maintenance_action`, `technical_document`

### REQ-KG-02: Edge Types (Canonical)
`HAS_COMPONENT`, `HAS_SENSOR`, `INSPECTED_BY`, `PRODUCED_IMAGE`, `DESCRIBED_BY`, `HAS_ANOMALY`, `SHOWS_DEFECT`, `HAS_SYMPTOM`, `ASSOCIATED_WITH`, `POSSIBLE_CAUSE`, `REQUIRES_INSPECTION`, `RESOLVED_BY`, `SUPPORTED_BY_DOCUMENT`, `CONFIRMED_BY_EVIDENCE`

### REQ-KG-03: Node Provenance (every node must have)
`record_id`, `source_dataset_id`, `source_file`, `timestamp` (from original data), `evidence` (how derived), `verification_status` (verified/inferred/hypothetical/confirmed), `confidence` (float or null)

### REQ-KG-04: Edge Provenance (every edge must have)
`type` (canonical edge name), `verification_status`, `evidence`, `provenance` (dataset_mapping / model_prediction / ner / graph_ranking / user_confirmed), `confidence` (float or null)

### REQ-KG-05: Graph Construction Source
- Machine/Component/Sensor nodes: from dataset mappings.
- Anomaly nodes: from `anomalies` table (image and sensor analysis results).
- TextReport nodes: from `text_records` table.
- Symptom/Defect nodes: from `text_entities` and image analysis results.
- RootCauseCandidate nodes: from `root_cause_candidates` table.
- TechnicalDocument nodes: from `documents` table (RAG).

### REQ-KG-06: Interactive Visualization (Cytoscape.js — MANDATORY)
All interactions listed in graph-visualization.md must be implemented:
- Zoom, pan, drag nodes.
- Click → node/edge detail panel.
- Search by name/ID.
- Filter by type, edge type, machine, verification_status.
- Expand/collapse neighbours.
- Highlight root-cause paths (BFS to evidence nodes).
- Reset view, export JSON/PNG.

### REQ-KG-07: Detail Panels
**Node panel**: id, type, label, record_id, source_dataset, source_file, timestamp, prediction, score, verification_status, evidence.
**Edge panel**: source_label, target_label, type, evidence, provenance, verification_status, confidence.

### REQ-KG-08: Root-Cause Graph Mode
- Root-cause candidates displayed as gold stars (hypothetical) or green stars (confirmed).
- Highest-ranked candidate path highlighted.
- Legend overlay shown.

### REQ-KG-09: Graph Analytics
Backend (NetworkX):
- Degree centrality, betweenness centrality, connected components, community detection.
- Returned via GET /api/graph/{id}/analytics.
- Never presented as causal evidence.

### REQ-KG-10: API
| Method | Path | Implemented |
|--------|------|-------------|
| POST | /api/graph/build | ⚠️ Stub |
| GET | /api/graph/{id} | ⚠️ Stub |
| GET | /api/graph/{id}/nodes | ⚠️ Stub (UUID bug) |
| GET | /api/graph/{id}/edges | ⚠️ Stub (UUID bug) |
| GET | /api/graph/{id}/paths | ⚠️ Stub |
| GET | /api/graph/{id}/analytics | ⚠️ Stub |
| GET | /api/graph/{id}/export | ⚠️ Stub |

### REQ-KG-11: Empty State
- When no analysis results exist: empty state with instructions to run image/sensor/text analysis first.

## Acceptance Criteria
- build_graph() on sensor analysis creates ≥1 machine node and ≥1 anomaly node.
- Every node has non-null verification_status and evidence.
- Cytoscape.js renders graph with correct colors/shapes per node type.
- Selecting a node opens detail panel with ≥5 fields.
- Root-cause path highlighting works end-to-end.
- Export JSON returns { nodes: [...], edges: [...] }.
