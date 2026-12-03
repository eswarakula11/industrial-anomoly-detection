# Requirements — Dataset Management

## Overview
Dataset Management is the entry point for all data. It handles file upload, automatic schema inspection, user-controlled column mapping, validation display, and re-inspection. It is fully implemented and the primary tested module.

## Current Implementation State
- Upload, inspect, map, list, detail, delete: **working** ✅
- Re-inspect endpoint: **present** ✅
- Column heuristics: **working** ✅
- Frontend DatasetManagement.tsx page: **working** ✅
- Re-upload conflict detection: **not yet implemented** ❌
- Unsupported-schema warning: **not yet implemented** ❌

## Requirements

### REQ-DM-01: File Upload
- Accept: JPG, JPEG, PNG, TIFF, BMP (images); CSV, XLSX, JSON, Parquet (tabular); TXT, DOCX, PDF (text).
- Reject: any extension not in the above list → 400 with clear message.
- File size limit: configurable via `MAX_UPLOAD_SIZE_MB` (default 500 MB).
- Filename sanitized: non-alphanumeric chars → `_`, prefixed with 8-hex UUID fragment.
- Files stored at `uploads/{dataset_id}/{safe_filename}`.
- SHA-256 checksum stored per file.

### REQ-DM-02: Automatic Schema Inspection (runs immediately after upload)
For **tabular** files (CSV, XLSX, JSON, Parquet):
- Read with pandas; detect dtypes.
- Per column: `column_name`, `dtype`, `n_missing`, `n_unique`, `sample_values` (first 5 non-null).
- Detect timestamp range (columns named with "time" or "date").
- Detect unique machine ID count (columns named with "machine" and "id").
- Detect label distribution (columns named with "label" or "anomaly", ≤10 unique values).
- Heuristic role suggestions (SUGGESTIONS ONLY — user must confirm).

For **image** files:
- Read with Pillow: format, width, height, channels, mode.

For **text** files (TXT, DOCX, PDF):
- Extract text; compute: total_chars, total_lines, avg_line_length, n_records.

### REQ-DM-03: Column Role Suggestions (Heuristics — user must confirm)
| Role | Heuristic |
|------|-----------|
| timestamp | Column name contains "time" or "date" |
| machine_id | Name contains "machine" AND "id" |
| component_id | Name contains "component" AND "id" |
| sensor_id | Name contains "sensor" AND "id" |
| inspection_id | Name contains "inspection" AND "id" |
| anomaly_label | Name contains "label" or "anomaly", ≤10 unique values |
| defect_label | Name contains "defect" AND "label" |
| root_cause_label | Name contains "root" AND "cause" |
| image_path | Name contains "image"/"path"/"img", sample value ends in .jpg/.png/.tiff/.bmp |
| fault_description | dtype=object, avg_len>50, name contains "description" or "fault" |
| maintenance_action | dtype=object, avg_len>50, name contains "action" or "maintenance" |
| sensor_column | dtype=float/int, nunique>10 (numeric measurement) |

**All suggestions are labeled "Suggested (heuristic)" in the UI. User must confirm or override.**

### REQ-DM-04: User-Controlled Column Mapping
- User selects a role → column_name for each role from dropdowns.
- Multiple sensor columns allowed (stored as separate DatasetMapping rows with role="sensor_column").
- Setting a role to "none" does not create a mapping row.
- Saving mappings sets `dataset.status = "mapped"`.
- Mappings stored in `dataset_mappings` table per dataset.

### REQ-DM-05: Validation Display
After upload + inspect, display:
- Number of records, columns, files.
- Per-column: name, dtype, missing count, unique count, sample values, suggested role.
- Label distribution (where detected).
- Timestamp range (where detected).
- Unique machine IDs (where detected).
- Duplicate row count.

### REQ-DM-06: API Endpoints
| Method | Path | Implemented |
|--------|------|-------------|
| POST | /api/datasets/upload | ✅ |
| GET | /api/datasets | ✅ |
| GET | /api/datasets/{id} | ✅ |
| POST | /api/datasets/{id}/inspect | ✅ |
| PUT | /api/datasets/{id}/mappings | ✅ |
| DELETE | /api/datasets/{id} | ✅ |

### REQ-DM-07: Re-upload Conflict Detection (not yet implemented)
- When additional files are uploaded to an existing dataset: re-run inspection.
- If a previously mapped column no longer exists in the new schema → warn the user.
- Display: "Column '{name}' was previously mapped to role '{role}' but is not found in the new file."
- User must re-confirm mappings before analysis is allowed.

### REQ-DM-08: Unsupported Schema Warning (not yet implemented)
- After inspection, if a tabular file has: no numeric columns AND no datetime column AND no text column with avg_len > 20 → display warning: "No recognisable analysis columns found. Please check your file."
- Warning is non-blocking — user can still proceed with manual mapping.

### REQ-DM-09: Empty State
- When no datasets exist: show EmptyState with upload instructions and supported format list.
- When a dataset is selected but has no columns (e.g., image dataset): show appropriate message.

## Acceptance Criteria
- Upload a CSV file → dataset appears in list with correct n_records and column count.
- Upload an image file → dataset appears with file_type="image".
- Map columns → status changes to "mapped".
- Delete dataset → record and files gone.
- Upload unsupported extension → 400 error with message.
- Re-inspect → old columns replaced with new schema.
