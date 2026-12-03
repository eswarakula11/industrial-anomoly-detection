# Requirements — GNN Root-Cause Analysis

## Overview
Rank possible root causes using Graph Neural Networks (GCN, GraphSAGE, GAT) when labeled data exists, or an exploratory heuristic baseline when it doesn't. Candidates start as `hypothetical` and can only be upgraded to `confirmed` by user action with evidence.

## Current State
- Service `app/services/gnn_service.py`: stub ⚠️
- API `/api/root-cause/rank`: wired ⚠️
- API `/api/gnn/train`: stub ⚠️
- Root-cause confirmation endpoint: missing ❌
- `root_cause_confirmations` table: defined in DB ✅
- Frontend `RootCauseAnalysis.tsx`: empty state ❌

## Requirements

### REQ-GNN-01: Models (PyTorch Geometric)
| Model | Architecture |
|-------|-------------|
| GCN | GCNConv layers |
| GraphSAGE | SAGEConv with neighbour sampling |
| GAT | GATConv with multi-head attention (heads=4) |
| Exploratory | Graph heuristic (no training) |

### REQ-GNN-02: Node Feature Encoding
- Node type: one-hot encoding over 12 types.
- Anomaly score: float (0 if not an anomaly node).
- Degree: normalized degree centrality.
- Concatenated into feature vector (feature_dim configurable, default 64).

### REQ-GNN-03: Supervision Handling
- **Labels available** (root_cause_label mapped): train GNN for node classification → score nodes by class probability.
- **No labels**: use exploratory ranking. Score = 0.4 × anomaly_proximity + 0.3 × degree_centrality + 0.3 × aggregated_anomaly_score.
- Supervision type stored as `supervision_type = "trained"` or `"exploratory"` in every candidate row.
- Never mix exploratory scores with trained model output.

### REQ-GNN-04: Root-Cause Candidate Output
Every ranked candidate stored in `root_cause_candidates`:
- `rank`: integer starting at 1 (1 = highest ranked).
- `score`: float [0,1].
- `model_name`: "gcn" / "sage" / "gat" / "exploratory".
- `supervision_type`: "trained" / "exploratory".
- `verification_status`: always starts as "hypothetical".
- `supporting_nodes`: list of node IDs that contributed to the score.
- `evidence_paths`: list of BFS paths (max depth 4) to evidence nodes.
- `source_records`: list of original record IDs.
- `evidence`: human-readable score derivation text.

### REQ-GNN-05: Evidence Path Extraction
- BFS from each root-cause candidate to evidence nodes (types: anomaly, defect, symptom, technical_document).
- Max depth: 4 hops.
- Up to 3 paths per candidate stored.

### REQ-GNN-06: Root-Cause Confirmation (REQ-GNN-08)
- POST /api/root-cause/{candidate_id}/confirm
- Body: `{ "confirmation_evidence": "non-empty string", "confirmed_by": "username", "linked_record_id": "optional" }`
- Validation: `confirmation_evidence` must be non-empty → 422 if empty.
- Actions: insert `root_cause_confirmations` row + set `candidate.verification_status = "confirmed"`.
- No automated process may call this endpoint.

### REQ-GNN-07: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/gnn/train | Train GNN model (requires labeled data) |
| GET | /api/gnn/models | List trained models |
| POST | /api/root-cause/rank | Rank candidates |
| GET | /api/root-cause/{analysis_id} | Get ranked candidates |
| POST | /api/root-cause/{candidate_id}/confirm | Confirm with evidence |

### REQ-GNN-08: Frontend
- Model selector (exploratory default; GNN models if labeled).
- Supervision type label always visible on each candidate card.
- Candidates listed by rank with score badge.
- Evidence paths shown as node-chain or mini-graph.
- Confirm button → modal requiring evidence text.
- Confirmed candidates show green star badge.

## Acceptance Criteria
- Exploratory ranking produces ≥1 candidate when graph has ≥1 machine and ≥1 anomaly node.
- Every candidate has `verification_status = "hypothetical"` initially.
- Confirm endpoint with valid evidence → status = "confirmed", RootCauseConfirmation row created.
- Confirm with empty evidence → 422 error.
- No candidate automatically promoted to confirmed.
