# Tasks — Dataset Management

## Status Key: ✅ Done | ⚠️ Partial | ❌ Not started

| ID | Task | Status | Notes |
|----|------|--------|-------|
| T-DM-01 | File upload endpoint with sanitize + checksum | ✅ | datasets.py |
| T-DM-02 | File extension validation, reject unknown types | ✅ | detect_file_type() |
| T-DM-03 | File size limit check | ✅ | MAX_UPLOAD_SIZE_MB |
| T-DM-04 | Tabular inspector: pandas read, column stats | ✅ | dataset_inspection.py |
| T-DM-05 | Image inspector: Pillow dimensions + format | ✅ | dataset_inspection.py |
| T-DM-06 | Text inspector: TXT/DOCX/PDF text extraction | ✅ | dataset_inspection.py |
| T-DM-07 | Column role heuristics (13 role types) | ✅ | suggest_column_role() |
| T-DM-08 | Store DatasetColumn rows after inspection | ✅ | upload endpoint |
| T-DM-09 | Re-inspect endpoint (POST /{id}/inspect) | ✅ | Clears + re-populates columns |
| T-DM-10 | Column mapping save endpoint (PUT /{id}/mappings) | ✅ | Multi-value roles supported |
| T-DM-11 | Dataset list endpoint | ✅ | GET /api/datasets |
| T-DM-12 | Dataset detail endpoint (files, columns, mappings) | ✅ | GET /api/datasets/{id} |
| T-DM-13 | Dataset delete endpoint + file cleanup | ✅ | shutil.rmtree |
| T-DM-14 | Frontend upload UI with file input + button | ✅ | DatasetManagement.tsx |
| T-DM-15 | Frontend dataset list sidebar | ✅ | Click to select |
| T-DM-16 | Frontend schema table (columns, types, suggestions) | ✅ | DatasetManagement.tsx |
| T-DM-17 | Frontend column mapping dropdowns | ✅ | All 13 roles |
| T-DM-18 | Frontend empty state when no datasets | ✅ | EmptyState component |
| T-DM-19 | Frontend save mappings → status → "mapped" | ✅ | Confirmed working |
| T-DM-20 | Write test: upload CSV → n_records correct | ❌ | Needs test fixture CSV |
| T-DM-21 | Write test: upload image → inspect returns dimensions | ❌ | Needs test fixture image |
| T-DM-22 | Write test: unsupported extension → 400 | ❌ | |
| T-DM-23 | Write test: delete → files gone from disk | ❌ | |
| T-DM-24 | Write test: mapping save → status = "mapped" | ❌ | |
| T-DM-25 | Implement re-upload conflict detection (REQ-DM-07) | ❌ | Compare old columns to new schema |
| T-DM-26 | Implement unsupported-schema warning (REQ-DM-08) | ❌ | Return warning in inspect response |
| T-DM-27 | Fix UUID-string mismatch in DatasetFile query | ⚠️ | `filter(DatasetFile.dataset_id == ds_id_str)` — verify correct with GUID type |
| T-DM-28 | Add n_duplicates to DatasetDetail API response | ❌ | Currently inspected but not stored |
| T-DM-29 | Frontend: show label distribution bar chart | ❌ | Recharts BarChart |
| T-DM-30 | Frontend: show timestamp range | ❌ | Currently not displayed |
