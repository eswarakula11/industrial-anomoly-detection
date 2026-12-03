# Tasks — GNN Root-Cause Analysis

| ID | Task | Status |
|----|------|--------|
| T-GNN-01 | Implement exploratory_ranking() with NetworkX | ⚠️ Outline exists |
| T-GNN-02 | Implement evidence path extraction (BFS, max depth 4) | ⚠️ |
| T-GNN-03 | Implement rank_root_causes() service end-to-end | ⚠️ |
| T-GNN-04 | Fix UUID-string bug in GNN service queries | ❌ |
| T-GNN-05 | Implement PyG Data construction from graph nodes/edges | ❌ |
| T-GNN-06 | Implement GCNModel | ❌ |
| T-GNN-07 | Implement GraphSAGEModel | ❌ |
| T-GNN-08 | Implement GATModel | ❌ |
| T-GNN-09 | Implement GNN training loop (supervised path) | ❌ |
| T-GNN-10 | POST /api/root-cause/{candidate_id}/confirm endpoint | ❌ MISSING |
| T-GNN-11 | Validation: confirmation_evidence must not be empty | ❌ |
| T-GNN-12 | Fix UUID-string bug in root_cause API endpoints | ❌ |
| T-GNN-13 | Build RootCauseAnalysis.tsx: model selector, rank button | ❌ |
| T-GNN-14 | Build candidate cards: rank, score, supervision_type badge | ❌ |
| T-GNN-15 | Build evidence path display (node chain list) | ❌ |
| T-GNN-16 | Build confirm button + evidence modal | ❌ |
| T-GNN-17 | Build confirmed candidate badge (green star) | ❌ |
| T-GNN-18 | Build empty state | ❌ |
| T-GNN-19 | Write test: exploratory ranking with toy graph | ❌ |
| T-GNN-20 | Write test: every candidate has verification_status="hypothetical" | ❌ |
| T-GNN-21 | Write test: confirm with evidence → status="confirmed" | ❌ |
| T-GNN-22 | Write test: confirm with empty evidence → 422 | ❌ |
| T-GNN-23 | Write test: RootCauseConfirmation row created on confirm | ❌ |
