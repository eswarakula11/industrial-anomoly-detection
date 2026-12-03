# Tasks — Multimodal Feature Fusion

| ID | Task | Status |
|----|------|--------|
| T-MMF-01 | Implement _match_by_inspection_id() | ⚠️ Outline exists |
| T-MMF-02 | Implement _match_by_machine_timestamp() | ⚠️ Outline exists |
| T-MMF-03 | Build matching report with all required fields | ⚠️ |
| T-MMF-04 | Generate data quality warnings | ⚠️ |
| T-MMF-05 | Implement early fusion (concatenation) | ⚠️ |
| T-MMF-06 | Implement late fusion (weighted average) | ❌ |
| T-MMF-07 | Implement attention fusion | ❌ |
| T-MMF-08 | run_multimodal_analysis() service end-to-end | ⚠️ Outline exists |
| T-MMF-09 | GET /api/multimodal/results/{id} endpoint | ❌ |
| T-MMF-10 | Build MultimodalAnalysis.tsx: dataset selectors, run | ❌ |
| T-MMF-11 | Build matching report UI: group table, unmatched list | ❌ |
| T-MMF-12 | Build data quality warnings banner | ❌ |
| T-MMF-13 | Build empty state | ❌ |
| T-MMF-14 | Write test: shared inspection_id → 1 matched group | ❌ |
| T-MMF-15 | Write test: no shared IDs → 0 matched, all unmatched | ❌ |
| T-MMF-16 | Write test: matching report always returned | ❌ |
| T-MMF-17 | Write test: fusion only for groups with ≥2 modalities | ❌ |
