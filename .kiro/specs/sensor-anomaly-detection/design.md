# Design — Sensor Anomaly Detection

## Processing Pipeline

```
Tabular dataset (CSV/XLSX/JSON/Parquet)
  │
  ▼
Load via pandas using column mappings
  sensor_cols, timestamp_col, machine_col, label_col
  │
  ▼
Temporal Structure Detection
  detect_temporal_structure(df, timestamp_col)
  → has_temporal: bool
  │
  ├── [no temporal] → IsolationForest / OneClassSVM / Autoencoder
  └── [temporal]    → any model including LSTM / GRU
  │
  ▼
Preprocessing
  handle_missing (interpolate → fill_mean)
  StandardScaler.fit_transform(X)
  [if LSTM/GRU] create_sliding_windows(X, window_size, stride)
  │
  ▼
Model.fit(X) [unsupervised] or Model.fit(X, y) [supervised]
Model.predict(X) → (scores [0,1], predictions [0,1])
  │
  ▼
Store Anomaly rows + SensorRecord rows
  │
  ▼
Return { analysis_id, n_processed, n_anomalies, has_temporal, status }
```

## Module Design

### `app/ml/sensor/preprocessing.py`
```python
def load_sensor_data(filepath, ext) → pd.DataFrame
def detect_temporal_structure(df, timestamp_col) → dict {has_temporal, n_records, time_range, interval_stats}
def preprocess_sensor_data(df, sensor_cols, timestamp_col, handle_missing) → (X: np.ndarray, timestamps: pd.Series|None)
def create_sliding_windows(data, window_size=10, stride=1) → np.ndarray  # shape (n_windows, window_size, n_features)
```

### `app/ml/sensor/detectors.py`
```python
class IsolationForestDetector:
    def fit(X) → None
    def predict(X) → (scores, labels)  # scores in [0,1], labels 0/1
    def feature_importance() → None  # not available

class OneClassSVMDetector:
    def fit(X) → None
    def predict(X) → (scores, labels)

class AutoencoderDetector:
    def __init__(input_dim, hidden_dim=64, latent_dim=16, device="auto")
    def fit(X, epochs=50, lr=1e-3, batch_size=32) → {"history": []}
    def predict(X) → (scores, labels)  # scores = reconstruction MSE normalized

class RandomForestDetector:
    def fit(X, y, feature_names=None) → {"train_accuracy": float}
    def predict(X) → (scores, labels)
    def feature_importance() → dict {feature_name: importance}

class LSTMDetector:
    def __init__(input_dim, hidden_dim=64, n_layers=2, device="auto")
    def fit(X_windows, y_windows, epochs=20, lr=1e-3) → {"history": []}
    def predict(X_windows) → (scores, labels)
```

### `app/services/sensor_service.py`
```python
def run_sensor_analysis(db, dataset_id, model_name="isolation_forest", params=None) → dict
```

## Key Decision: UUID String Queries
All `db.query(Anomaly).filter(Anomaly.analysis_id == analysis_id_str)` must use the **string form** of the ID, not a UUID object. The GUID TypeDecorator stores as VARCHAR(36).

## Time-Series Response Format
```json
GET /api/sensor/results/{id}/timeseries
{
  "timestamps": ["2024-01-01T00:00:00", ...],
  "sensors": {
    "temperature": [72.1, 73.4, ...],
    "pressure": [101.2, 99.8, ...]
  },
  "anomaly_scores": [0.12, 0.89, ...],
  "anomaly_flags": [0, 1, ...]
}
```

## Frontend Chart Design
```
[Recharts LineChart, responsive container]
- X axis: timestamp (or row index if no timestamp)
- Y axes: one per sensor column (dual-axis or normalized overlay)
- Anomaly regions: red shading where anomaly_flag=1
- Hover tooltip: exact values + anomaly score
- Reference line: configurable anomaly threshold
```
