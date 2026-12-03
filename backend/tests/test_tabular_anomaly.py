"""Focused tests for uploaded-record sensor and graph anomaly detection."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.tabular_anomaly_service import (
    detect_dataset_anomalies,
    inspect_uploaded_frame,
    normalize_detection_options,
)


def _industrial_frame():
    rng = np.random.RandomState(12)
    temperatures = rng.normal(72, 1.5, 28)
    vibrations = rng.normal(0.18, 0.025, 28)
    temperatures[-1] = 105
    vibrations[-1] = 1.4
    return pd.DataFrame({
        "temperature_c": temperatures,
        "vibration_mm_s": vibrations,
        "machine_group": ["press" if i % 2 else "pump" for i in range(28)],
        "record_id": range(28),
        "anomaly_label": ["anomaly" if i == 27 else "normal" for i in range(28)],
    })


def test_detection_scores_uploaded_rows_and_builds_their_graph():
    frame = _industrial_frame()
    frame.loc[2, "temperature_c"] = np.nan

    result = detect_dataset_anomalies(frame)

    assert result["summary"]["total_records"] == len(frame)
    assert result["dataset"]["missing_values"] == 1
    assert result["dataset"]["sensor_features"] == ["temperature_c", "vibration_mm_s"]
    assert len(result["records"]) == len(frame)
    assert len(result["graph"]["nodes"]) == len(frame)
    assert result["graph"]["nodes"][27]["data"]["row_id"] == 27
    assert result["graph"]["nodes"][27]["data"]["type"] == "anomaly"
    assert result["records"][27]["row"]["temperature_c"] == 105
    assert result["records"][27]["prediction"] == "POTENTIAL ANOMALY"
    assert result["records"][27]["detection_methods"]
    assert all(0 <= record["score"] <= 1 for record in result["records"])
    assert all(
        edge["data"]["source"] in {node["data"]["id"] for node in result["graph"]["nodes"]}
        and edge["data"]["target"] in {node["data"]["id"] for node in result["graph"]["nodes"]}
        for edge in result["graph"]["edges"]
    )
    assert "evaluation" not in result
    assert "model_name" not in result


def test_operating_limits_are_configurable_and_provide_specific_reasons():
    frame = pd.DataFrame({
        "temperature": [20, 21, 22, 38],
        "pressure": [100, 101, 100, 102],
    })
    result = detect_dataset_anomalies(frame, {
        "methods": ["limits"],
        "limits": {"temperature": {"max": 30}},
    })

    record = result["records"][3]
    assert record["prediction"] == "POTENTIAL ANOMALY"
    assert "temperature exceeded its configured upper limit 30 (observed 38)" in record["reason"]
    assert record["detection_methods"] == ["limits"]


def test_zscore_iqr_multivariate_and_graph_methods_adapt_to_numeric_features():
    frame = pd.DataFrame({
        "load_pct": [49, 50, 51, 50, 49, 90],
        "rpm": [1000, 1005, 998, 1001, 1002, 1800],
        "event_time": pd.date_range("2024-01-01", periods=6, freq="h").astype(str),
        "status": ["ok"] * 6,
    })
    preview = inspect_uploaded_frame(frame)
    assert preview["sensor_features"] == ["load_pct", "rpm"]
    result = detect_dataset_anomalies(frame, {
        "methods": ["zscore", "iqr", "multivariate", "graph"],
        "z_score_threshold": 1.5,
    })

    assert len(result["graph"]["nodes"]) == 6
    assert result["records"][5]["prediction"] == "POTENTIAL ANOMALY"
    assert set(result["records"][5]["method_scores"]) == {
        "zscore", "iqr", "multivariate", "graph",
    }
    assert any("statistically unusual" in reason for reason in result["records"][5]["reason"].split("; "))


def test_operating_limit_validation_rejects_reversed_bounds_and_unknown_columns():
    with pytest.raises(ValueError, match="minimum limit.*exceeds"):
        normalize_detection_options({"limits": {"temperature": {"min": 50, "max": 20}}})

    with pytest.raises(ValueError, match="not numerical sensor features"):
        detect_dataset_anomalies(
            _industrial_frame(),
            {"limits": {"not_a_sensor": {"max": 1}}},
        )


def test_empty_method_selection_and_invalid_threshold_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        normalize_detection_options({"methods": []})
    with pytest.raises(ValueError, match="between 0 and 1"):
        normalize_detection_options({"score_threshold": 1.1})


def test_constant_sensor_and_missing_values_do_not_create_invalid_scores():
    frame = pd.DataFrame({
        "constant_sensor": [4, 4, 4, 4],
        "variable_sensor": [2.0, np.nan, 2.2, 2.1],
    })

    result = detect_dataset_anomalies(frame)

    assert all(np.isfinite(record["score"]) for record in result["records"])
    assert result["dataset"]["missing_values"] == 1


def test_csv_upload_preview_and_detection_api_use_uploaded_records():
    content = (
        "record_id,temperature,pressure,maintenance_required\n"
        "0,20,100,0\n"
        "1,21,101,0\n"
        "2,22,100,0\n"
        "3,20,102,0\n"
        "4,21,99,0\n"
        "5,45,103,1\n"
    )
    with TestClient(app) as client:
        upload = client.post(
            "/api/datasets/upload",
            files=[("files", ("sensor_readings.csv", content.encode(), "text/csv"))],
            data={"dataset_name": "sensor_detection_test", "dataset_type": "auto"},
        )
        assert upload.status_code == 200
        dataset_id = upload.json()["data"]["dataset_id"]
        try:
            preview = client.get(f"/api/datasets/{dataset_id}/preview")
            assert preview.status_code == 200
            assert preview.json()["data"]["sensor_features"] == ["temperature", "pressure"]

            response = client.post(
                f"/api/datasets/{dataset_id}/anomaly-detection",
                json={
                    "options": {
                        "methods": ["limits"],
                        "limits": {"temperature": {"max": 30}},
                    },
                },
            )
            assert response.status_code == 200
            result = response.json()["data"]
            assert result["summary"]["total_records"] == 6
            assert result["graph"]["nodes"][5]["data"]["row_id"] == 5
            assert result["records"][5]["prediction"] == "POTENTIAL ANOMALY"
            assert "configured upper limit 30" in result["records"][5]["reason"]
        finally:
            client.delete(f"/api/datasets/{dataset_id}")
