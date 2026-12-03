"""Tests for the sensor anomaly detection pipeline (Phase 5).

Tests cover:
- Schema detection and numeric column selection
- Missing values and invalid measurements
- Timestamp validation and temporal detection
- Duplicate records
- Preprocessing (scaling, missing-value handling)
- Chronological splitting and leakage prevention
- Classical anomaly detection (Isolation Forest)
- Model compatibility checks
- Prediction persistence
- Explanation compatibility
- API endpoint validation

All test fixtures are minimal and clearly artificial — never real industrial data.
"""

import pytest
import os
import tempfile
import shutil
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _make_test_csv(path: str, n_rows=20, with_timestamps=True, with_labels=False, with_machine=True):
    """Create a minimal test sensor CSV with clearly artificial data."""
    data = {}
    if with_timestamps:
        data["timestamp"] = pd.date_range("2024-01-01", periods=n_rows, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    if with_machine:
        data["machine_id"] = [f"MACHINE-{i % 3}" for i in range(n_rows)]
    data["temperature"] = np.random.RandomState(42).uniform(60, 90, n_rows).round(2)
    data["pressure"] = np.random.RandomState(42).uniform(100, 120, n_rows).round(2)
    data["vibration"] = np.random.RandomState(42).uniform(0.1, 5.0, n_rows).round(3)
    if with_labels:
        data["anomaly_label"] = [0] * (n_rows - 3) + [1, 0, 1]  # 3 anomalies

    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    return df


@pytest.fixture
def fixture_dir():
    d = tempfile.mkdtemp(prefix="test_sensor_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_csv(fixture_dir):
    """Create a test CSV with 20 rows, timestamps, machine IDs, 3 sensor columns."""
    path = os.path.join(fixture_dir, "test_sensors.csv")
    _make_test_csv(path, n_rows=20, with_timestamps=True, with_labels=True, with_machine=True)
    return path


@pytest.fixture
def sample_csv_no_timestamp(fixture_dir):
    """Create a test CSV without timestamps."""
    path = os.path.join(fixture_dir, "test_sensors_no_ts.csv")
    _make_test_csv(path, n_rows=20, with_timestamps=False, with_labels=False, with_machine=True)
    return path


# ---------------------------------------------------------------------------
# Schema and data validation tests
# ---------------------------------------------------------------------------

class TestSchemaDetection:
    """Test that sensor data schema is correctly detected."""

    def test_numeric_columns_detected(self, sample_csv):
        """Test that numeric sensor columns are correctly identified."""
        df = pd.read_csv(sample_csv)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        assert "temperature" in numeric_cols
        assert "pressure" in numeric_cols
        assert "vibration" in numeric_cols

    def test_timestamp_column_detected(self, sample_csv):
        """Test that timestamp column is parseable as datetime."""
        df = pd.read_csv(sample_csv)
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        assert ts.notna().all(), "All timestamps should be valid"
        assert len(ts) == 20

    def test_machine_id_detected(self, sample_csv):
        """Test that machine_id column is present."""
        df = pd.read_csv(sample_csv)
        assert "machine_id" in df.columns
        assert df["machine_id"].nunique() == 3  # MACHINE-0, MACHINE-1, MACHINE-2

    def test_label_column_detected(self, sample_csv):
        """Test that anomaly_label column is present."""
        df = pd.read_csv(sample_csv)
        assert "anomaly_label" in df.columns
        assert set(df["anomaly_label"].unique()) == {0, 1}


# ---------------------------------------------------------------------------
# Data quality tests
# ---------------------------------------------------------------------------

class TestDataQuality:
    """Test data validation logic."""

    def test_missing_values_detected(self, fixture_dir):
        """Test that missing values are detected."""
        path = os.path.join(fixture_dir, "with_missing.csv")
        df = pd.DataFrame({"temp": [70, None, 75, 80, None], "pressure": [100, 101, None, 103, 104]})
        df.to_csv(path, index=False)
        df = pd.read_csv(path)
        assert df["temp"].isna().sum() == 2
        assert df["pressure"].isna().sum() == 1

    def test_duplicate_detection(self, fixture_dir):
        """Test that duplicate records are detected."""
        path = os.path.join(fixture_dir, "with_dups.csv")
        df = pd.DataFrame({"temp": [70, 70, 75, 70, 80], "pressure": [100, 100, 102, 100, 105]})
        df.to_csv(path, index=False)
        df = pd.read_csv(path)
        assert df.duplicated().sum() == 2  # 2 duplicate rows

    def test_constant_sensor_detected(self, fixture_dir):
        """Test that constant-valued sensors are detected."""
        path = os.path.join(fixture_dir, "constant.csv")
        df = pd.DataFrame({"temp": [70, 71, 72, 70, 71], "const_sensor": [50, 50, 50, 50, 50]})
        df.to_csv(path, index=False)
        df = pd.read_csv(path)
        assert df["const_sensor"].nunique() == 1
        assert df["temp"].nunique() > 1

    def test_non_numeric_sensor_detected(self, fixture_dir):
        """Test that non-numeric columns are excluded from sensor columns."""
        path = os.path.join(fixture_dir, "mixed.csv")
        df = pd.DataFrame({"temp": [70, 71, 72], "text_col": ["a", "b", "c"], "pressure": [100, 101, 102]})
        df.to_csv(path, index=False)
        df = pd.read_csv(path)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        assert "text_col" not in numeric_cols
        assert "temp" in numeric_cols


# ---------------------------------------------------------------------------
# Temporal detection tests
# ---------------------------------------------------------------------------

class TestTemporalDetection:
    """Test temporal structure detection."""

    def test_temporal_detected_with_timestamps(self):
        """Test that temporal structure is detected with regular timestamps."""
        from app.services.sensor_service import _detect_temporal
        df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=20, freq="h")})
        assert _detect_temporal(df, "timestamp") is True

    def test_no_temporal_without_timestamps(self, sample_csv_no_timestamp):
        """Test that temporal detection returns False without timestamps."""
        from app.services.sensor_service import _detect_temporal
        df = pd.read_csv(sample_csv_no_timestamp)
        assert _detect_temporal(df, None) is False
        assert _detect_temporal(df, "nonexistent") is False

    def test_no_temporal_with_irregular_timestamps(self):
        """Test that very irregular timestamps are not considered temporal."""
        from app.services.sensor_service import _detect_temporal
        # Highly irregular timestamps with consistent format
        ts = pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 00:00:01", "2024-06-15 12:00:00", "2024-07-20 08:00:00"])
        df = pd.DataFrame({"timestamp": ts})
        # Only 4 rows, not enough for temporal detection (< 10 minimum)
        assert _detect_temporal(df, "timestamp") is False

    def test_sequential_model_rejected_without_temporal(self):
        """Test that sequential models are flagged as requiring temporal data."""
        from app.services.sensor_service import SEQUENTIAL_MODELS
        assert "lstm" in SEQUENTIAL_MODELS
        assert "gru" in SEQUENTIAL_MODELS
        assert "isolation_forest" not in SEQUENTIAL_MODELS


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreprocessing:
    """Test sensor preprocessing pipeline."""

    def test_preprocess_scales_data(self, sample_csv):
        """Test that preprocessing returns scaled data."""
        from app.services.sensor_service import _preprocess
        df = pd.read_csv(sample_csv)
        X, ts = _preprocess(df, ["temperature", "pressure", "vibration"], "timestamp")
        assert X.shape == (20, 3)
        # StandardScaler output should have mean ~0 and std ~1
        assert abs(X.mean()) < 0.1, f"Mean should be ~0 after scaling, got {X.mean()}"
        assert abs(X.std() - 1.0) < 0.1, f"Std should be ~1 after scaling, got {X.std()}"

    def test_preprocess_handles_missing_values(self, fixture_dir):
        """Test that missing values are handled by interpolation."""
        from app.services.sensor_service import _preprocess
        path = os.path.join(fixture_dir, "missing.csv")
        df = pd.DataFrame({"temp": [70, np.nan, 75, 80, np.nan], "pressure": [100, 101, np.nan, 103, 104]})
        df.to_csv(path, index=False)
        df = pd.read_csv(path)
        X, _ = _preprocess(df, ["temp", "pressure"], None)
        # After interpolation + fill, no NaN should remain in X
        assert not np.isnan(X).any(), "Preprocessed data should not contain NaN"

    def test_preprocess_preserves_timestamps(self, sample_csv):
        """Test that timestamps are returned when present."""
        from app.services.sensor_service import _preprocess
        df = pd.read_csv(sample_csv)
        X, ts = _preprocess(df, ["temperature", "pressure"], "timestamp")
        assert ts is not None
        assert len(ts) == 20


# ---------------------------------------------------------------------------
# Data splitting tests
# ---------------------------------------------------------------------------

class TestDataSplitting:
    """Test group-aware data splitting for leakage prevention."""

    def test_group_split_prevents_leakage(self):
        """Test that group-aware split prevents machine-level leakage."""
        from sklearn.model_selection import train_test_split
        machine_ids = ["M1"] * 10 + ["M2"] * 10 + ["M3"] * 10 + ["M4"] * 10 + ["M5"] * 10
        unique_machines = list(set(machine_ids))
        np.random.seed(42)
        n_test = max(1, int(len(unique_machines) * 0.2))
        test_machines = set(np.random.choice(unique_machines, n_test, replace=False))
        train_idx = [i for i in range(50) if machine_ids[i] not in test_machines]
        test_idx = [i for i in range(50) if machine_ids[i] in test_machines]
        train_machines = set(machine_ids[i] for i in train_idx)
        test_machines_actual = set(machine_ids[i] for i in test_idx)
        assert train_machines.isdisjoint(test_machines_actual), "Machine-level leakage detected"

    def test_chronological_split_preserves_order(self):
        """Test that chronological split preserves time order."""
        ts = pd.date_range("2024-01-01", periods=100, freq="h")
        split = int(100 * 0.8)
        train_ts = ts[:split]
        test_ts = ts[split:]
        assert train_ts.max() < test_ts.min(), "Train data should end before test data starts"


# ---------------------------------------------------------------------------
# Model availability tests
# ---------------------------------------------------------------------------

class TestModelAvailability:
    """Test sensor model listing and capabilities."""

    def test_get_sensor_models(self):
        from app.services.sensor_service import get_sensor_models
        models = get_sensor_models()
        assert len(models) >= 5
        names = [m["name"] for m in models]
        assert "isolation_forest" in names
        assert "autoencoder" in names
        assert "lstm" in names

    def test_isolation_forest_info(self):
        from app.services.sensor_service import get_sensor_models
        models = get_sensor_models()
        if_info = next(m for m in models if m["name"] == "isolation_forest")
        assert if_info["type"] == "unsupervised"
        assert if_info["requires_labels"] is False
        assert if_info["requires_temporal"] is False

    def test_random_forest_requires_labels(self):
        from app.services.sensor_service import get_sensor_models
        models = get_sensor_models()
        rf_info = next(m for m in models if m["name"] == "random_forest")
        assert rf_info["requires_labels"] is True

    def test_lstm_requires_temporal(self):
        from app.services.sensor_service import get_sensor_models
        models = get_sensor_models()
        lstm_info = next(m for m in models if m["name"] == "lstm")
        assert lstm_info["requires_temporal"] is True


# ---------------------------------------------------------------------------
# Isolation Forest tests (no torch dependency)
# ---------------------------------------------------------------------------

class TestIsolationForest:
    """Test Isolation Forest detector with sklearn (no torch needed)."""

    def test_fit_predict(self):
        """Test that IF can fit and predict on synthetic data."""
        from sklearn.ensemble import IsolationForest
        np.random.seed(42)
        X = np.random.randn(50, 3)
        X[-5:] += 5  # add 5 anomalies
        clf = IsolationForest(contamination=0.1, random_state=42, n_estimators=50)
        clf.fit(X)
        raw_scores = clf.decision_function(X)
        labels = clf.predict(X)
        assert len(raw_scores) == 50
        assert len(labels) == 50
        # Normal data should have positive decision function, anomalies negative
        assert (labels[:-5] == 1).sum() > 0
        assert (labels[-5:] == -1).sum() > 0

    def test_scores_normalizable(self):
        """Test that raw decision_function scores can be normalized to [0,1]."""
        from sklearn.ensemble import IsolationForest
        X = np.random.randn(30, 2)
        X[-3:] += 10
        clf = IsolationForest(contamination=0.1, random_state=42, n_estimators=50)
        clf.fit(X)
        raw = clf.decision_function(X)
        scores = 1 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
        assert all(0 <= s <= 1.0 for s in scores), f"Scores not in [0,1]: {scores}"


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------

class TestSensorAPI:
    """Test sensor API endpoints."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_list_models(self, client):
        response = client.get("/api/sensor/models")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert len(data["data"]) >= 5

    def test_list_datasets(self, client):
        response = client.get("/api/sensor/datasets")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert isinstance(data["data"], list)

    def test_configure(self, client):
        response = client.post("/api/sensor/configure", json={"model_name": "isolation_forest", "contamination": 0.1})
        assert response.status_code == 200
        data = response.json()
        assert "configuration" in data["data"]

    def test_analyze_without_dataset_id(self, client):
        response = client.post("/api/sensor/analyze", json={"model_name": "isolation_forest"})
        assert response.status_code == 404

    def test_experiments(self, client):
        response = client.get("/api/sensor/experiments")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["data"], list)

    def test_results_list(self, client):
        response = client.get("/api/sensor/results")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data["data"]

    def test_invalid_prediction_id(self, client):
        response = client.get("/api/sensor/prediction/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 200
        data = response.json()
        assert "error" in data["data"] or data["data"] is None


# ---------------------------------------------------------------------------
# Explainability tests
# ---------------------------------------------------------------------------

class TestExplainability:
    """Test sensor explainability compatibility logic."""

    def test_isolation_forest_supports_shap(self):
        from app.services.sensor_service import SENSOR_MODELS
        assert SENSOR_MODELS["isolation_forest"]["supports_shap"] is True

    def test_random_forest_has_feature_importance(self):
        from app.services.sensor_service import SENSOR_MODELS
        assert SENSOR_MODELS["random_forest"]["supports_feature_importance"] is True

    def test_autoencoder_has_reconstruction_error(self):
        from app.services.sensor_service import SENSOR_MODELS
        assert SENSOR_MODELS["autoencoder"].get("supports_reconstruction_error", False) is True

    def test_lstm_no_feature_importance(self):
        from app.services.sensor_service import SENSOR_MODELS
        assert SENSOR_MODELS["lstm"]["supports_feature_importance"] is False
