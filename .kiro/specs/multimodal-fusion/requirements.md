# Requirements — Multimodal Feature Fusion

## Overview
Match records across image, sensor, and text modalities using shared identifiers or timestamps. Fuse feature embeddings only for genuinely matched records. Generate a matching report. Unmatched records are analyzed independently — never force-matched.

## Current State
- Service `app/services/multimodal_service.py`: stub ⚠️
- API `/api/multimodal/analyze`: wired ⚠️
- Frontend `MultimodalAnalysis.tsx`: empty state ❌

## Requirements

### REQ-MMF-01: Record Matching
Match records from different modality datasets using these strategies (in priority order):
1. **Direct ID match**: shared `inspection_id` or `event_id` across datasets.
2. **Machine + component + timestamp**: same machine_id + component_id + timestamps within ±N minutes.
3. **Machine + timestamp**: same machine_id + timestamps within ±N minutes (broader).
4. **Explicit mapping file**: user-provided CSV with record ID columns for each modality.

A matched group requires ≥2 modalities present. Groups with only one modality are reported as unmatched.

### REQ-MMF-02: No Fabricated Relationships
- If no records match on any criterion → all records are analyzed independently.
- Never create fused embeddings or graph edges from unmatched records.
- Matching report must always show: n_matched, n_unmatched_per_modality, match_key_used, data_quality_warnings.

### REQ-MMF-03: Matching Report
Required fields in matching report:
```json
{
  "matching_method": "machine_id + timestamp ±30min",
  "total_matched_groups": 12,
  "total_unmatched": {"image": 5, "sensor": 3, "text": 0},
  "matched_groups": [
    {
      "group_id": "G001",
      "machine_id": "MACHINE-001",
      "match_key": "inspection_id=INS-42",
      "modalities": {"image": true, "sensor": true, "text": false},
      "missing_modalities": ["text"],
      "image_record_id": "uuid",
      "sensor_record_id": "uuid",
      "text_record_id": null
    }
  ],
  "data_quality_warnings": ["3 sensor records have no matching image or text record"]
}
```

### REQ-MMF-04: Fusion Methods
| Method | Description | When to use |
|--------|-------------|------------|
| Early (concatenation) | Concat embeddings from all present modalities, optional PCA | Default |
| Late (weighted) | Weighted average of per-modality anomaly scores | When embeddings unavailable |
| Attention | Learnable soft weights over modality embeddings | Advanced, requires labels |

### REQ-MMF-05: Timestamp Proximity
- Default window: ±30 minutes.
- Configurable via `params.timestamp_window_minutes`.
- If either record lacks a timestamp → cannot use timestamp-based matching.

### REQ-MMF-06: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/multimodal/analyze | Run matching + fusion |
| GET | /api/multimodal/results/{id} | Matching report + fused results |

### REQ-MMF-07: Frontend
- Select datasets for each modality (image, sensor, text — all optional).
- Configure matching strategy and timestamp window.
- Run → show matching report with matched/unmatched counts.
- Show matched groups table with modality status icons.
- Show data quality warnings prominently.
- Empty state when no datasets uploaded.

## Acceptance Criteria
- Two datasets with shared inspection_id → 1 matched group in report.
- Two datasets with no shared IDs and no timestamps → 0 matched groups, all records in unmatched.
- Matching report always returned even when nothing matches.
- Fusion embeddings only created for matched groups.
- No graph edges created from this module directly (that's the graph service's job).
