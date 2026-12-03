# Requirements — Sensor Anomaly Detection

## Overview
Detect abnormal behaviour in user-uploaded machine sensor data. Supports unsupervised (Isolation Forest, One-Class SVM, Autoencoder) and supervised (Random Forest, LSTM, GRU) models. Sequential models only applied when temporal structure is detected.

## Current State
- Service `app/services/sensor_service.py`: stub with lazy imports ⚠️
- ML modules `app/ml/sensor/`: preprocessing.py, detectors.py — stubs ⚠️
- API endpoint `/api/sensor/analyze`: wired to service ⚠️
- Frontend page `SensorAnalysis.tsx`: empty state ❌

## Requirements

### REQ-SEN-01: Supported Input
- Tabular datasets: CSV, XLSX, JSON, Parquet.
- Any number of numeric sensor columns (temperature, pressure, vibration, etc.).
- Optional: timestamp column, machine_id column, anomaly_label column.

### REQ-SEN-02: Temporal Structure Detection (mandatory gate)
Before model selection, detect temporal structure:
- Timestamp column mapped AND values parse as datetime AND after sorting: `std(intervals)/median(intervals) < 2`.
- Result stored in model run metadata: `temporal_structure: bool`.
- If no temporal structure → only Isolation Forest / One-Class SVM / Autoencoder available.
- If temporal structure → LSTM and GRU also available.
- User never allowed to select LSTM/GRU on non-temporal data.

### REQ-SEN-03: Models
| Model | Supervision | Temporal required | Notes |
|-------|-------------|------------------|-------|
| Isolation Forest | Unsupervised | No | Default when no labels |
| One-Class SVM | Unsupervised | No | Slower on large data |
| Autoencoder | Unsupervised | No (better with) | PyTorch, reconstruction error |
| Random Forest | Supervised | No | Requires anomaly_label column |
| LSTM | Supervised/unsup | YES | Sliding window input |
| GRU | Supervised/unsup | YES | Sliding window input |

### REQ-SEN-04: Preprocessing
- Handle missing values: interpolate (default) or fill mean or drop (configurable).
- Scale features: StandardScaler fitted on training data.
- Sliding window: window_size (default 10), stride (default 1) — LSTM/GRU only.

### REQ-SEN-05: Anomaly Output
For each sensor record, store in `anomalies`:
- `source_type` = "sensor"
- `source_record_id` = row index as string
- `analysis_id` = model_run.id
- `machine_id` = mapped machine_id column value
- `prediction` = "normal" or "anomaly"
- `anomaly_score` = float in [0,1]
- `model_name` = detector name
- `verification_status` = "inferred"

Also store `SensorRecord` row with `sensor_values = {col: value}` dict.

### REQ-SEN-06: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/sensor/analyze | Start analysis |
| GET | /api/sensor/results/{analysis_id} | Paginated results |
| GET | /api/sensor/results/{analysis_id}/timeseries | Time-series data for charting |

### REQ-SEN-07: Frontend
- Dataset selector (sensor/tabular datasets only).
- Model selector (filtered to temporal/non-temporal based on detected structure).
- Sensor column multi-select.
- Run button with progress.
- Time-series chart (Recharts LineChart) with anomaly highlights.
- Feature importance bar chart (SHAP/RF).
- Empty state when no sensor datasets.

## Acceptance Criteria
- Isolation Forest runs on an uploaded CSV with ≥2 numeric columns.
- Scores are all in [0,1].
- LSTM endpoint rejects non-temporal data with a clear message.
- Every Anomaly row has source_record_id, machine_id (if mapped), verification_status="inferred".
- No anomaly score is fabricated.
