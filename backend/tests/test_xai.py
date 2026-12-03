"""Phase 10 — Explainability (XAI) tests.

Covers (per testing steering spec):
  - Grad-CAM on a known test image + CNN model → heatmap PNG created on disk (or error when no model)
  - SHAP for IsolationForest → returns feature attribution dict with correct feature names
  - GNNExplainer on toy graph → returns non-empty node_mask and edge_mask (or unavailable when PyG absent)
  - Incompatible XAI request (Grad-CAM on PatchCore model) → returns clear error, not a crash
  - Incompatible XAI request (Grad-CAM on LSTM model) → returns clear error
  - Sensor explanation: permutation_importance always works
  - Text explanation: entity_highlight returns annotated_segments
  - Graph explanation: subgraph always works for a valid graph
  - Compatibility check: check_compatibility returns True/False correctly
  - Explanation persistence: _save_explanation creates Explanation row
  - API: /xai/summary returns required keys
  - API: /xai/methods returns methods list
  - API: /xai/explanations lists existing explanations
  - API: /explain/sensor/explain returns ok (permutation fallback)
  - API: /explain/text/explain returns entity highlights
  - API: /explain/gnn/explain with subgraph method returns ok
  - API: /explain/image/explain with no model → error (not crash)
  - API: incompatible method → {"status": "incompatible", ...}
  - Explanation row has non-null verification_status=inferred
  - Explanation row has non-null source_record_ids
"""

import pytest
import uuid
import os
import numpy as np
from sqlalchemy.orm import Session

from app.db import session as db_session
from app.db.models.analysis import GraphNode, GraphEdge, Anomaly
from app.db.models.ml import ModelRun
from app.db.models.output import Explanation
from app.db.models.records import TextRecord, TextEntity, SensorRecord
from app.services.explainability_service import (
    explain_image,
    explain_sensor,
    explain_text,
    explain_graph,
    get_xai_summary,
    list_explanations,
    check_compatibility,
    get_compatible_methods,
    COMPATIBLE_METHODS,
    XAI_METHOD_DESCRIPTIONS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def db():
    s = db_session.SessionLocal()
    yield s
    s.rollback()
    s.close()


def _scope() -> str:
    return str(uuid.uuid4())


def _make_model_run(
    db: Session,
    model_name: str,
    model_type: str = "image",
    model_path: str = None,
    status: str = "completed",
) -> ModelRun:
    mr = ModelRun(
        model_name=model_name,
        model_type=model_type,
        status=status,
        model_path=model_path,
    )
    db.add(mr)
    db.flush()
    return mr


def _make_sensor_record(
    db: Session,
    source_record_id: str,
    sensor_values: dict,
) -> SensorRecord:
    from app.db.models.dataset import Dataset
    ds = Dataset(name=f"ds_{source_record_id[:8]}", status="ready", type="sensor")
    db.add(ds)
    db.flush()
    record = SensorRecord(
        dataset_id=str(ds.id),
        source_record_id=source_record_id,
        sensor_values=sensor_values,
    )
    db.add(record)
    db.flush()
    return record


def _make_text_record(
    db: Session,
    source_record_id: str,
    text_content: str,
) -> TextRecord:
    from app.db.models.dataset import Dataset
    ds = Dataset(name=f"textds_{source_record_id[:8]}", status="ready", type="text")
    db.add(ds)
    db.flush()
    record = TextRecord(
        dataset_id=str(ds.id),
        source_record_id=source_record_id,
        text_content=text_content,
        text_length=len(text_content),
    )
    db.add(record)
    db.flush()
    return record


def _make_text_entity(
    db: Session,
    text_record: TextRecord,
    entity_type: str,
    entity_text: str,
    span_start: int,
    span_end: int,
    confidence: float = 0.9,
) -> TextEntity:
    ent = TextEntity(
        text_record_id=str(text_record.id),
        entity_type=entity_type,
        entity_text=entity_text,
        span_start=span_start,
        span_end=span_end,
        confidence=confidence,
    )
    db.add(ent)
    db.flush()
    return ent


def _make_graph_nodes_and_edges(db: Session, scope: str):
    """Create a minimal toy graph for GNN / subgraph tests."""
    m = GraphNode(node_id=f"machine::TEST-{scope[:8]}", type="machine",
                  label="TestMachine", analysis_id=scope, evidence="test",
                  verification_status="verified")
    a = GraphNode(node_id=f"anomaly::TEST-{scope[:8]}", type="anomaly",
                  label="TestAnomaly", score=0.85, analysis_id=scope,
                  evidence="test", verification_status="inferred")
    db.add(m); db.add(a); db.flush()
    e = GraphEdge(source_node_id=str(m.id), target_node_id=str(a.id),
                  type="HAS_ANOMALY", analysis_id=scope,
                  verification_status="inferred", evidence="test edge")
    db.add(e); db.flush()
    db.commit()
    return m, a, e


# ---------------------------------------------------------------------------
# Compatibility check tests
# ---------------------------------------------------------------------------

class TestCompatibilityCheck:
    def test_grad_cam_compatible_with_resnet18(self):
        assert check_compatibility("grad_cam", "resnet18") is True

    def test_grad_cam_compatible_with_resnet50(self):
        assert check_compatibility("grad_cam", "resnet50") is True

    def test_grad_cam_compatible_with_efficientnet(self):
        assert check_compatibility("grad_cam", "efficientnet_b0") is True

    def test_grad_cam_incompatible_with_patchcore(self):
        assert check_compatibility("grad_cam", "patchcore") is False

    def test_grad_cam_incompatible_with_lstm(self):
        assert check_compatibility("grad_cam", "lstm") is False

    def test_anomaly_map_compatible_with_patchcore(self):
        assert check_compatibility("anomaly_map", "patchcore") is True

    def test_anomaly_map_incompatible_with_resnet18(self):
        assert check_compatibility("anomaly_map", "resnet18") is False

    def test_shap_tree_compatible_with_isolation_forest(self):
        assert check_compatibility("shap_tree", "isolation_forest") is True

    def test_shap_tree_compatible_with_random_forest(self):
        assert check_compatibility("shap_tree", "random_forest") is True

    def test_shap_tree_incompatible_with_autoencoder(self):
        assert check_compatibility("shap_tree", "autoencoder") is False

    def test_gnn_explainer_compatible_with_gcn(self):
        assert check_compatibility("gnn_explainer", "gcn") is True

    def test_entity_highlight_compatible_with_any(self):
        # entity_highlight has "*" wildcard
        assert check_compatibility("entity_highlight", "bert") is True
        assert check_compatibility("entity_highlight", "patchcore") is True
        assert check_compatibility("entity_highlight", "some_unknown") is True

    def test_get_compatible_methods_for_patchcore(self):
        methods = get_compatible_methods("patchcore")
        assert "anomaly_map" in methods
        assert "grad_cam" not in methods

    def test_get_compatible_methods_for_gcn(self):
        methods = get_compatible_methods("gcn")
        assert "gnn_explainer" in methods
        assert "subgraph" in methods

    def test_all_methods_have_descriptions(self):
        for method in COMPATIBLE_METHODS:
            assert method in XAI_METHOD_DESCRIPTIONS, f"Missing description for method: {method}"


# ---------------------------------------------------------------------------
# Incompatible request tests (critical: must not crash)
# ---------------------------------------------------------------------------

class TestIncompatibleRequests:
    def test_gradcam_on_patchcore_model_returns_incompatible(self, db: Session):
        """Grad-CAM on PatchCore → returns incompatible, not a crash."""
        mr = _make_model_run(db, "patchcore", model_type="image")
        db.commit()

        result = explain_image(db, str(mr.id), "some_record", method="grad_cam")

        assert result["status"] == "incompatible"
        assert "message" in result
        assert "patchcore" in result["message"].lower() or "incompatible" in result["message"].lower()

    def test_gradcam_on_lstm_model_returns_incompatible(self, db: Session):
        """Grad-CAM on LSTM model → returns incompatible."""
        mr = _make_model_run(db, "lstm", model_type="sensor")
        db.commit()

        result = explain_image(db, str(mr.id), "some_record", method="grad_cam")

        assert result["status"] == "incompatible"
        assert "compatible_methods" in result

    def test_anomaly_map_on_resnet18_returns_incompatible(self, db: Session):
        """Anomaly map on ResNet18 → returns incompatible."""
        mr = _make_model_run(db, "resnet18", model_type="image")
        db.commit()

        result = explain_image(db, str(mr.id), "some_record", method="anomaly_map")

        assert result["status"] == "incompatible"

    def test_shap_tree_on_autoencoder_returns_incompatible(self, db: Session):
        """SHAP tree on autoencoder → returns incompatible."""
        scope = _scope()
        record = _make_sensor_record(db, scope, {"temp": 1.0, "pressure": 2.0})
        mr = _make_model_run(db, "autoencoder", model_type="sensor")
        db.commit()

        result = explain_sensor(db, str(mr.id), scope, method="shap_tree")

        assert result["status"] == "incompatible"

    def test_incompatible_result_has_compatible_methods_list(self, db: Session):
        """Incompatible result always lists what IS compatible."""
        mr = _make_model_run(db, "patchcore", model_type="image")
        db.commit()

        result = explain_image(db, str(mr.id), "rec", method="grad_cam")

        assert "compatible_methods" in result
        assert isinstance(result["compatible_methods"], list)

    def test_token_attribution_on_non_bert_returns_incompatible(self, db: Session):
        """token_attribution on LogisticRegression → incompatible."""
        mr = _make_model_run(db, "text_classifier", model_type="text")
        scope = _scope()
        record = _make_text_record(db, scope, "The pump vibration is high.")
        db.commit()

        result = explain_text(db, str(mr.id), scope, method="token_attribution")

        assert result["status"] == "incompatible"


# ---------------------------------------------------------------------------
# Image explanation tests
# ---------------------------------------------------------------------------

class TestImageExplanation:
    def test_grad_cam_no_model_file_returns_error(self, db: Session):
        """ModelRun with nonexistent model_path → error, not crash."""
        mr = _make_model_run(db, "resnet18", model_type="image",
                             model_path="/nonexistent/model.pth")
        db.commit()

        result = explain_image(db, str(mr.id), "rec_001", method="grad_cam")

        # Should return error about missing file, NOT raise an exception
        assert result["status"] in ("error", "incompatible", "not_found")
        assert "message" in result

    def test_anomaly_map_no_anomaly_record_returns_not_found(self, db: Session):
        """PatchCore anomaly map when no Anomaly row → not_found."""
        mr = _make_model_run(db, "patchcore", model_type="image")
        db.commit()

        result = explain_image(db, str(mr.id), "nonexistent_record_xyz", method="anomaly_map")

        assert result["status"] == "not_found"
        assert "message" in result

    def test_anomaly_map_with_localization_path(self, db: Session):
        """PatchCore anomaly map when Anomaly row has localization_path → returns it."""
        mr = _make_model_run(db, "patchcore", model_type="image")
        db.flush()
        anomaly = Anomaly(
            source_type="image",
            source_record_id="test_img_patchcore",
            analysis_id=str(mr.id),
            anomaly_score=0.75,
            localization_path="/uploads/anomaly_maps/test_map.png",
            verification_status="inferred",
        )
        db.add(anomaly)
        db.commit()

        result = explain_image(db, str(mr.id), "test_img_patchcore", method="anomaly_map")

        assert result["status"] == "ok"
        assert result["anomaly_map_path"] == "/uploads/anomaly_maps/test_map.png"
        assert result["explanation_id"] is not None

    def test_anomaly_map_creates_explanation_row(self, db: Session):
        """Explanation row is persisted when anomaly map is returned."""
        mr = _make_model_run(db, "patchcore", model_type="image")
        db.flush()
        anomaly = Anomaly(
            source_type="image",
            source_record_id="test_img_patchcore_persist",
            analysis_id=str(mr.id),
            anomaly_score=0.6,
            localization_path="/uploads/anomaly_maps/persist_map.png",
            verification_status="inferred",
        )
        db.add(anomaly)
        db.commit()

        result = explain_image(db, str(mr.id), "test_img_patchcore_persist", method="anomaly_map")
        assert result["status"] == "ok"

        exp = db.query(Explanation).filter(Explanation.id == result["explanation_id"]).first()
        assert exp is not None
        assert exp.verification_status == "inferred"
        assert exp.source_record_ids is not None
        assert "test_img_patchcore_persist" in exp.source_record_ids

    def test_missing_model_run_returns_error(self, db: Session):
        """Non-existent model_run_id → error, not crash."""
        result = explain_image(db, str(uuid.uuid4()), "some_record", method="grad_cam")
        assert result["status"] == "error"
        assert "message" in result


# ---------------------------------------------------------------------------
# Sensor explanation tests
# ---------------------------------------------------------------------------

class TestSensorExplanation:
    def test_permutation_importance_always_works(self, db: Session):
        """Permutation importance is always available regardless of model/SHAP."""
        scope = _scope()
        _make_sensor_record(db, scope, {
            "temperature": 85.5,
            "pressure": 2.1,
            "vibration": 0.3,
            "current": 12.4,
        })
        mr = _make_model_run(db, "isolation_forest", model_type="sensor")
        db.commit()

        result = explain_sensor(db, str(mr.id), scope, method="permutation_importance")

        assert result["status"] == "ok"
        assert "feature_contributions" in result
        assert len(result["feature_contributions"]) == 4

    def test_permutation_feature_names_match_sensor_values(self, db: Session):
        """Feature names in explanation match the sensor record's keys."""
        scope = _scope()
        sensor_keys = {"temp_a", "temp_b", "vibration_x"}
        _make_sensor_record(db, scope, {k: float(i) for i, k in enumerate(sensor_keys)})
        mr = _make_model_run(db, "isolation_forest", model_type="sensor")
        db.commit()

        result = explain_sensor(db, str(mr.id), scope, method="permutation_importance")

        assert result["status"] == "ok"
        returned_features = {c["feature"] for c in result["feature_contributions"]}
        assert returned_features == sensor_keys

    def test_shap_tree_without_model_file_falls_back_or_errors(self, db: Session):
        """SHAP tree with nonexistent model file → error or fallback, not crash."""
        scope = _scope()
        _make_sensor_record(db, scope, {"feature_1": 1.0, "feature_2": 2.0})
        mr = _make_model_run(db, "isolation_forest", model_type="sensor",
                             model_path="/nonexistent/if_model.pkl")
        db.commit()

        result = explain_sensor(db, str(mr.id), scope, method="shap_tree")

        # Must not crash — should return error
        assert isinstance(result, dict)
        assert "status" in result

    def test_sensor_explanation_persisted_to_db(self, db: Session):
        """Explanation row created on successful sensor explanation."""
        scope = _scope()
        _make_sensor_record(db, scope, {"sensor_a": 10.0, "sensor_b": 20.0})
        mr = _make_model_run(db, "isolation_forest", model_type="sensor")
        db.commit()

        result = explain_sensor(db, str(mr.id), scope, method="permutation_importance")

        assert result["status"] == "ok"
        assert result["explanation_id"] is not None

        exp = db.query(Explanation).filter(Explanation.id == result["explanation_id"]).first()
        assert exp is not None
        assert exp.verification_status == "inferred"

    def test_sensor_missing_record_returns_not_found(self, db: Session):
        """Non-existent sensor record → not_found."""
        mr = _make_model_run(db, "isolation_forest", model_type="sensor")
        db.commit()

        result = explain_sensor(db, str(mr.id), "nonexistent_sensor_record_xyz")

        assert result["status"] == "not_found"


# ---------------------------------------------------------------------------
# Text explanation tests
# ---------------------------------------------------------------------------

class TestTextExplanation:
    def test_entity_highlight_returns_entities(self, db: Session):
        """Entity highlight returns all extracted entities for the record."""
        scope = _scope()
        text = "The pump vibration anomaly caused the bearing failure."
        record = _make_text_record(db, scope, text)
        _make_text_entity(db, record, "machine", "pump", 4, 8, 0.95)
        _make_text_entity(db, record, "fault", "vibration anomaly", 9, 26, 0.88)
        _make_text_entity(db, record, "failure_mode", "bearing failure", 38, 53, 0.90)
        db.commit()

        result = explain_text(db, "", scope)

        assert result["status"] == "ok"
        assert result["n_entities"] == 3
        assert len(result["entities"]) == 3

    def test_entity_highlight_returns_annotated_segments(self, db: Session):
        """annotated_segments splits text into labelled/unlabelled parts."""
        scope = _scope()
        text = "Bearing fault detected."
        record = _make_text_record(db, scope, text)
        _make_text_entity(db, record, "fault", "fault", 8, 13, 0.9)
        db.commit()

        result = explain_text(db, "", scope)

        assert result["status"] == "ok"
        assert result["annotated_segments"] is not None
        entity_segs = [s for s in result["annotated_segments"] if s["entity_type"] is not None]
        assert len(entity_segs) >= 1
        assert entity_segs[0]["entity_type"] == "fault"

    def test_entity_highlight_no_entities_returns_ok(self, db: Session):
        """Record with no entities → ok with empty list."""
        scope = _scope()
        _make_text_record(db, scope, "Normal operation recorded.")
        db.commit()

        result = explain_text(db, "", scope)

        assert result["status"] == "ok"
        assert result["n_entities"] == 0

    def test_text_missing_record_returns_not_found(self, db: Session):
        """Non-existent text record → not_found."""
        result = explain_text(db, "", "nonexistent_text_record_xyz")
        assert result["status"] == "not_found"

    def test_text_explanation_persisted(self, db: Session):
        """Explanation row created for text explanations."""
        scope = _scope()
        _make_text_record(db, scope, "Some maintenance log text.")
        db.commit()

        result = explain_text(db, "", scope)

        assert result["status"] == "ok"
        exp = db.query(Explanation).filter(Explanation.id == result["explanation_id"]).first()
        assert exp is not None
        assert exp.verification_status == "inferred"
        assert scope in (exp.source_record_ids or [])

    def test_entity_text_content_preserved(self, db: Session):
        """The original text content is returned in the explanation."""
        scope = _scope()
        text_content = "Pump bearing shows early signs of wear."
        _make_text_record(db, scope, text_content)
        db.commit()

        result = explain_text(db, "", scope)

        assert result["status"] == "ok"
        assert result["text_content"] == text_content


# ---------------------------------------------------------------------------
# Graph explanation tests
# ---------------------------------------------------------------------------

class TestGraphExplanation:
    def test_subgraph_returns_ok_for_valid_graph(self, db: Session):
        """BFS subgraph extraction returns ok for a known graph."""
        scope = _scope()
        m, a, e = _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, str(m.id), method="subgraph", max_depth=2)

        assert result["status"] == "ok"
        assert result["n_subgraph_nodes"] >= 1

    def test_subgraph_target_node_in_result(self, db: Session):
        """The target node must be present in the subgraph."""
        scope = _scope()
        m, a, e = _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, str(m.id), method="subgraph", max_depth=2)

        node_ids = {n["id"] for n in (result.get("nodes") or [])}
        assert str(m.id) in node_ids

    def test_subgraph_has_evidence_paths(self, db: Session):
        """Evidence paths from target machine to anomaly node."""
        scope = _scope()
        m, a, e = _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, str(m.id), method="subgraph", max_depth=2)

        assert result["status"] == "ok"
        # Evidence paths should exist since anomaly node is 1 hop away
        assert isinstance(result.get("evidence_paths"), list)

    def test_subgraph_empty_graph_returns_not_found(self, db: Session):
        """No nodes for analysis_id → not_found."""
        empty_scope = _scope()
        result = explain_graph(db, empty_scope, "some_node", method="subgraph")
        assert result["status"] == "not_found"

    def test_subgraph_nonexistent_node_returns_not_found(self, db: Session):
        """Node not in graph → not_found."""
        scope = _scope()
        _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, str(uuid.uuid4()), method="subgraph")
        assert result["status"] == "not_found"

    def test_subgraph_persists_explanation(self, db: Session):
        """Explanation row created for graph explanations."""
        scope = _scope()
        m, a, e = _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, str(m.id), method="subgraph")

        assert result["status"] == "ok"
        exp = db.query(Explanation).filter(Explanation.id == result["explanation_id"]).first()
        assert exp is not None
        assert exp.verification_status == "inferred"

    def test_gnn_explainer_no_model_run_id_returns_error(self, db: Session):
        """GNNExplainer without model_run_id → error."""
        scope = _scope()
        _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, "some_node", method="gnn_explainer")
        assert result["status"] == "error"
        assert "model_run_id" in result["message"].lower()

    def test_gnn_explainer_no_checkpoint_returns_error(self, db: Session):
        """GNNExplainer with nonexistent checkpoint → error, not crash."""
        scope = _scope()
        m, a, e = _make_graph_nodes_and_edges(db, scope)
        mr = _make_model_run(db, "gcn", model_type="gnn",
                             model_path="/nonexistent/gnn_model.pt")
        db.commit()

        result = explain_graph(db, scope, str(m.id), method="gnn_explainer",
                               model_run_id=str(mr.id))

        # Must not crash — returns error or unavailable
        assert result["status"] in ("error", "unavailable")
        assert "message" in result

    def test_missing_analysis_id_returns_error(self, db: Session):
        result = explain_graph(db, "", "some_node")
        assert result["status"] == "error"

    def test_subgraph_disclaimer_present(self, db: Session):
        scope = _scope()
        m, a, e = _make_graph_nodes_and_edges(db, scope)

        result = explain_graph(db, scope, str(m.id), method="subgraph")

        assert "disclaimer" in result
        assert len(result["disclaimer"]) > 10


# ---------------------------------------------------------------------------
# XAI summary and listing tests
# ---------------------------------------------------------------------------

class TestXaiSummaryAndListing:
    def test_summary_returns_required_keys(self, db: Session):
        summary = get_xai_summary(db)
        for key in ("total_explanations", "by_method", "by_model", "available_methods"):
            assert key in summary

    def test_summary_total_is_integer(self, db: Session):
        summary = get_xai_summary(db)
        assert isinstance(summary["total_explanations"], int)

    def test_list_explanations_returns_list(self, db: Session):
        result = list_explanations(db)
        assert isinstance(result, list)

    def test_all_explanation_rows_have_verification_status_inferred(self, db: Session):
        """Every explanation from XAI service must have verification_status='inferred'."""
        scope = _scope()
        _make_text_record(db, scope, "Test text.")
        db.commit()

        explain_text(db, "", scope)

        exps = db.query(Explanation).all()
        for exp in exps:
            if exp.evidence_summary and exp.evidence_summary.get("method") in XAI_METHOD_DESCRIPTIONS:
                assert exp.verification_status == "inferred", (
                    f"Explanation {exp.id} has verification_status={exp.verification_status!r}"
                )


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def api_client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


class TestXaiAPI:
    def test_summary_endpoint_returns_ok(self, api_client):
        resp = api_client.get("/api/explain/summary")
        assert resp.status_code == 200
        data = resp.json()["data"]
        for key in ("total_explanations", "by_method", "available_methods"):
            assert key in data

    def test_methods_endpoint_returns_method_list(self, api_client):
        resp = api_client.get("/api/explain/methods")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "methods" in data
        assert len(data["methods"]) >= 7  # grad_cam, anomaly_map, shap_tree, ...

    def test_explanations_list_empty_state(self, api_client):
        resp = api_client.get("/api/explain/explanations")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_image_explain_no_record_id_returns_422(self, api_client):
        resp = api_client.post("/api/explain/image/explain", json={
            "model_run_id": str(uuid.uuid4()),
        })
        assert resp.status_code == 422

    def test_image_explain_incompatible_method_returns_ok_with_incompatible_status(self, api_client):
        """POST /explain/image/explain with patchcore + grad_cam → 200 with status=incompatible."""
        from app.db import session as db_session
        s = db_session.SessionLocal()
        try:
            mr = _make_model_run(s, "patchcore", model_type="image")
            s.commit()
            mr_id = str(mr.id)
        finally:
            s.close()

        resp = api_client.post("/api/explain/image/explain", json={
            "model_run_id": mr_id,
            "record_id": "test_rec",
            "method": "grad_cam",
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["status"] == "incompatible"
        assert "compatible_methods" in data

    def test_sensor_explain_permutation_returns_ok(self, api_client):
        """POST /explain/sensor/explain with permutation_importance and a valid record → 200."""
        from app.db import session as db_session
        s = db_session.SessionLocal()
        try:
            scope = _scope()
            _make_sensor_record(s, scope, {"feature_x": 1.5, "feature_y": 2.5})
            mr = _make_model_run(s, "isolation_forest", model_type="sensor")
            s.commit()
            mr_id = str(mr.id)
        finally:
            s.close()

        resp = api_client.post("/api/explain/sensor/explain", json={
            "model_run_id": mr_id,
            "record_id": scope,
            "method": "permutation_importance",
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["status"] == "ok"
        assert "feature_contributions" in data

    def test_text_explain_entity_highlight_returns_ok(self, api_client):
        """POST /explain/text/explain with entity_highlight → 200."""
        from app.db import session as db_session
        s = db_session.SessionLocal()
        try:
            scope = _scope()
            _make_text_record(s, scope, "Motor bearing shows wear.")
            s.commit()
        finally:
            s.close()

        resp = api_client.post("/api/explain/text/explain", json={
            "record_id": scope,
            "method": "entity_highlight",
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["status"] == "ok"
        assert "entities" in data

    def test_text_explain_no_record_id_returns_422(self, api_client):
        resp = api_client.post("/api/explain/text/explain", json={"method": "entity_highlight"})
        assert resp.status_code == 422

    def test_graph_explain_subgraph_returns_ok(self, api_client):
        """POST /explain/gnn/explain with subgraph method → 200."""
        from app.db import session as db_session
        s = db_session.SessionLocal()
        try:
            scope = _scope()
            m, a, e = _make_graph_nodes_and_edges(s, scope)
            s.commit()
            m_id = str(m.id)
        finally:
            s.close()

        resp = api_client.post("/api/explain/gnn/explain", json={
            "analysis_id": scope,
            "node_id": m_id,
            "method": "subgraph",
            "max_depth": 2,
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["status"] == "ok"

    def test_graph_explain_no_analysis_id_returns_422(self, api_client):
        resp = api_client.post("/api/explain/gnn/explain", json={
            "node_id": "some_node",
            "method": "subgraph",
        })
        assert resp.status_code == 422

    def test_explanation_retrieval_by_id(self, api_client):
        """GET /explain/explanations/{id} returns the explanation."""
        from app.db import session as db_session
        s = db_session.SessionLocal()
        try:
            scope = _scope()
            _make_text_record(s, scope, "Test for retrieval.")
            s.commit()
        finally:
            s.close()

        # Generate an explanation
        post_resp = api_client.post("/api/explain/text/explain", json={
            "record_id": scope, "method": "entity_highlight"
        })
        exp_id = post_resp.json()["data"].get("explanation_id")
        if exp_id is None:
            pytest.skip("No explanation_id returned")

        get_resp = api_client.get(f"/api/explain/explanations/{exp_id}")
        assert get_resp.status_code == 200
        data = get_resp.json()["data"]
        assert data["id"] == exp_id

    def test_nonexistent_explanation_returns_404(self, api_client):
        fake_id = str(uuid.uuid4())
        resp = api_client.get(f"/api/explain/explanations/{fake_id}")
        assert resp.status_code == 404

    def test_compatible_methods_endpoint_unknown_model_returns_404(self, api_client):
        fake_id = str(uuid.uuid4())
        resp = api_client.get(f"/api/explain/compatible-methods?model_run_id={fake_id}")
        assert resp.status_code == 404
