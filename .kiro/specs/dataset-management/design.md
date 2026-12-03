# Design — Dataset Management

## Data Flow

```
User selects file(s) in browser
  → POST /api/datasets/upload (multipart/form-data)
  → sanitize_filename() → save to uploads/{dataset_id}/
  → compute SHA-256 checksum
  → detect_file_type() from extension
  → auto-inspect:
      CSV/XLSX/JSON/Parquet → inspect_tabular() → columns[]
      JPG/PNG/etc.          → inspect_image()   → dimensions
      TXT/DOCX/PDF          → inspect_text()    → length stats
  → store DatasetColumn rows for tabular files
  → update dataset.n_records
  → return { dataset_id, n_files, n_records, files[], message }

User reviews schema in DatasetManagement.tsx
  → columns displayed in table with suggested_role
  → user selects roles from dropdowns
  → PUT /api/datasets/{id}/mappings { machine_id: "col_A", sensor_column: ["col_B","col_C"], ... }
  → DatasetMapping rows created
  → dataset.status → "mapped"
```

## Key Functions (backend/app/services/dataset_inspection.py)

### `inspect_file(filepath, file_type)`
Dispatcher: routes to `inspect_tabular`, `inspect_image`, or `inspect_text` based on extension.

### `inspect_tabular(filepath, ext)`
Returns:
```json
{
  "file_type": "tabular",
  "format": "csv",
  "n_records": 1500,
  "n_columns": 8,
  "n_duplicates": 3,
  "columns": [{ "column_name": "...", "dtype": "float64", "n_missing": 0, "n_unique": 1500, "sample_values": [...], "suggested_role": "sensor_column" }],
  "time_range": { "start": "2024-01-01", "end": "2024-12-31", "column": "timestamp" },
  "unique_machine_ids": 5,
  "label_distribution": { "0": 1400, "1": 100 }
}
```

### `suggest_column_role(col_name, dtype, col_data)`
Returns a string role hint or `None`. Only heuristic — never enforced automatically.

## Database Tables Used

### datasets
```
id (GUID PK), name, type (image/sensor/text/multimodal/document),
status (uploaded/mapped/analyzed), n_records, n_files, created_at, updated_at
```

### dataset_files
```
id, dataset_id (FK), filename (safe), original_filename, filepath, file_type, file_size, checksum, created_at
```

### dataset_columns
```
id, dataset_id (FK), column_name, dtype, n_missing, n_unique, sample_values (JSON), suggested_role, created_at
```

### dataset_mappings
```
id, dataset_id (FK), role (e.g. "machine_id"), column_name, is_custom, created_at, updated_at
```

## Frontend DatasetManagement.tsx Design

```
┌─────────────────────────────────────────────────────────┐
│ Upload Area                                             │
│  [file input]  [Upload button]                          │
│  Supported: JPG, PNG, CSV, XLSX, JSON, TXT, DOCX, PDF  │
└─────────────────────────────────────────────────────────┘
┌──────────────────┐  ┌──────────────────────────────────┐
│ Dataset List     │  │ Dataset Detail                    │
│                  │  │                                   │
│ • Dataset A      │  │  Files: [ list ]                  │
│   2 files / 500  │  │                                   │
│   records / map. │  │  Schema Inspection:               │
│                  │  │  [table: col | type | missing     │
│ • Dataset B      │  │         unique | suggested_role]  │
│   1 file / 250   │  │                                   │
│   records / upl. │  │  Column Mapping:                  │
│                  │  │  Machine ID: [dropdown ▾]         │
│                  │  │  Timestamp: [dropdown ▾]          │
│                  │  │  Sensor cols: [multi-select]      │
│                  │  │  ...                               │
│                  │  │  [Save Mappings →]                 │
└──────────────────┘  └──────────────────────────────────┘
```

## API Response Shapes

### POST /api/datasets/upload
```json
{
  "status": "ok",
  "data": {
    "dataset_id": "uuid-string",
    "name": "My Sensor Data",
    "type": "data",
    "n_files": 1,
    "n_records": 500,
    "files": [{"original_filename": "sensors.csv", "saved_as": "abc12345_sensors.csv", "file_type": "data"}],
    "message": "Files uploaded and inspected."
  }
}
```

### GET /api/datasets
```json
{
  "status": "ok",
  "data": [
    {"id": "...", "name": "...", "type": "data", "status": "mapped", "n_records": 500, "n_files": 1, "created_at": "..."}
  ]
}
```
