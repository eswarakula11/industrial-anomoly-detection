# Tasks — Sensor Anomaly Detection

| ID | Task | Status |
|----|------|--------|
| T-SEN-01 | Implement load_sensor_data() for CSV/XLSX/JSON/Parquet | ⚠️ Outline exists |
| T-SEN-02 | Implement detect_temporal_structure() | ⚠️ Outline exists |
| T-SEN-03 | Implement preprocess_sensor_data() with missing-value handling + scaling | ⚠️ |
| T-SEN-04 | Implement create_sliding_windows() | ⚠️ |
| T-SEN-05 | Implement IsolationForestDetector (lazy sklearn import) | ⚠️ |
| T-SEN-06 | Implement OneClassSVMDetector | ⚠️ |
| T-SEN-07 | Implement AutoencoderDetector (lazy torch import) | ⚠️ |
| T-SEN-08 | Implement RandomForestDetector with feature_importance() | ⚠️ |
| T-SEN-09 | Implement LSTMDetector | ⚠️ |
| T-SEN-10 | Implement GRUDetector | ❌ |
| T-SEN-11 | Implement run_sensor_analysis() service end-to-end | ⚠️ Outline present |
| T-SEN-12 | Add model gate: reject LSTM/GRU if no temporal structure | ❌ |
| T-SEN-13 | Store SensorRecord rows with sensor_values dict | ⚠️ Partial |
| T-SEN-14 | Store Anomaly rows with all provenance fields | ⚠️ Partial |
| T-SEN-15 | Add timeseries API endpoint GET /api/sensor/results/{id}/timeseries | ❌ |
| T-SEN-16 | Fix UUID-string mismatch in sensor results query | ❌ |
| T-SEN-17 | Build SensorAnalysis.tsx: dataset selector, model selector, sensor multi-select | ❌ |
| T-SEN-18 | Build time-series chart with anomaly region highlighting | ❌ |
| T-SEN-19 | Build feature importance bar chart | ❌ |
| T-SEN-20 | Build empty state | ❌ |
| T-SEN-21 | Write test: temporal detection on CSV with timestamp column | ❌ |
| T-SEN-22 | Write test: IsolationForest predict → scores in [0,1] | ❌ |
| T-SEN-23 | Write test: LSTM rejected on non-temporal data | ❌ |
| T-SEN-24 | Write test: every Anomaly row has source_record_id | ❌ |
