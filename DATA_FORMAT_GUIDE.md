# Data Format Guide

This document describes the supported input formats and recommended schemas for each data type. The system is dataset-independent: it inspects your uploaded files and lets you map columns. These are sample schemas only — no fake records are generated.

## Image Data

### Supported Formats
JPG, JPEG, PNG, TIFF, BMP

### Upload Methods
1. **Direct image upload**: Upload image files directly. Each file becomes an image record.
2. **Tabular with image paths**: Upload a CSV/Excel file containing image file paths + metadata. Image files must be uploaded alongside or placed in the upload directory.

### Sample Schema (tabular with image paths)
| Column | Type | Description |
|--------|------|-------------|
| machine_id | string | Machine identifier |
| component_id | string | Component identifier |
| image_path | string | Path to image file (e.g., "img_001.jpg") |
| label | string | Defect label (optional, for supervised) |
| inspection_id | string | Inspection identifier (for multimodal matching) |
| timestamp | datetime | When the image was captured |

### Notes
- If uploading images directly, image dimensions and format are auto-detected.
- If using tabular with paths, image files must be accessible relative to the upload directory.
- Label column is optional. Without labels, unsupervised models (PatchCore) are used.

---

## Sensor Data

### Supported Formats
CSV, XLSX, JSON, Parquet

### Sample Schema
| Column | Type | Description |
|--------|------|-------------|
| timestamp | datetime | Time of reading |
| machine_id | string | Machine identifier |
| component_id | string | Component identifier (optional) |
| sensor_id | string | Sensor identifier (optional) |
| temperature | float | Temperature reading |
| pressure | float | Pressure reading |
| vibration | float | Vibration reading |
| rotational_speed | float | Rotational speed |
| torque | float | Torque |
| ... | ... | Any numerical sensor columns |
| anomaly_label | int | 0=normal, 1=anomaly (optional, for supervised) |

### Notes
- Timestamp column enables sequential models (LSTM, GRU). Without timestamps, only point-based models are used.
- Machine ID enables per-machine analysis.
- Any number of numerical sensor columns are supported.
- Anomaly label is optional. Without labels, unsupervised models (Isolation Forest, Autoencoder) are used.

---

## Text Data

### Supported Formats
TXT, CSV, JSON, XLSX, DOCX, PDF

### Sample Schema (CSV/Excel)
| Column | Type | Description |
|--------|------|-------------|
| machine_id | string | Machine identifier |
| component_id | string | Component identifier |
| timestamp | datetime | Date of record |
| maintenance_description | string | Free-text description |
| fault_description | string | Fault details |
| maintenance_action | string | Action taken |
| root_cause | string | Known root cause (optional, for training) |
| label | string | Classification label (optional) |

### Notes
- Free-text columns are identified by their content (high average string length).
- Entity extraction (Machine, Component, Fault, Symptom, etc.) runs on text columns.
- Multiple text columns can be mapped and analyzed together.
- If uploading TXT files directly, each file becomes a text record.

---

## Technical Documents (RAG Knowledge Base)

### Supported Formats
PDF, DOCX, TXT

### Purpose
Technical manuals, maintenance guides, equipment specifications, fault catalogs. Used for RAG retrieval to support root-cause analysis and LLM explanations.

### Notes
- Documents are chunked (default 512 tokens, 64 overlap) and embedded into FAISS.
- Each chunk retains its source document, page number, and section.
- Retrieval returns passages with full citations (title, page, file).

---

## Multimodal Matching

To enable multimodal fusion, datasets across modalities must share identifiers:

| Matching Key | Description |
|-------------|-------------|
| machine_id | Same machine across image, sensor, and text datasets |
| component_id | Same component across datasets |
| inspection_id | Shared inspection/event ID |
| timestamp | Timestamps within a configurable window (default 30 min) |
| explicit mapping | User-provided mapping file linking records |

### Matching Report
The system generates a matching report showing:
- Matched groups (which modalities are present).
- Unmatched records (which modality and why).
- Missing modalities per group.
- Data quality warnings.

Records that cannot be matched are analyzed independently — no relationships are fabricated.
