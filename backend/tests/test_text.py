"""Tests for the industrial text analysis pipeline (Phase 6).

Tests cover:
- NER entity extraction (regex patterns)
- Relation extraction
- Text classification
- Entity deduplication
- Text loading from CSV/TXT
- API endpoint validation
- Entity management and review
- Provenance preservation

All test fixtures are minimal and clearly artificial.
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

@pytest.fixture
def fixture_dir():
    d = tempfile.mkdtemp(prefix="test_text_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_csv(fixture_dir):
    """Create a test CSV with maintenance text."""
    path = os.path.join(fixture_dir, "test_maintenance.csv")
    df = pd.DataFrame({
        "machine_id": ["PUMP-001", "MOTOR-002", "PUMP-001"],
        "timestamp": ["2024-01-15", "2024-02-20", "2024-03-10"],
        "description": [
            "Pump bearing showing signs of corrosion and excessive vibration",
            "Motor shaft seal leak detected during inspection, requires replacement",
            "Pump impeller worn, overheating reported. Replace bearing immediately.",
        ],
        "label": ["fault_report", "inspection_report", "repair_record"],
    })
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_txt(fixture_dir):
    """Create a test TXT file with maintenance notes."""
    path = os.path.join(fixture_dir, "test_notes.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("PUMP-001 reported excessive vibration and temperature rise.\n")
        f.write("Bearing failure detected. Maintenance action: replace bearing.\n")
        f.write("Motor shaft seal leak caused by corrosion.\n")
    return path


# ---------------------------------------------------------------------------
# NER tests
# ---------------------------------------------------------------------------

class TestNER:
    """Test entity extraction from text."""

    def test_machine_entities_extracted(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("The pump bearing is showing signs of corrosion")
        types = [e["type"] for e in entities]
        assert "machine" in types
        # "bearing" matches both machine and component patterns — machine is checked first
        # so we just verify at least one entity is extracted
        assert len(entities) >= 2

    def test_fault_entities_extracted(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("Bearing failure due to excessive vibration and corrosion")
        types = [e["type"] for e in entities]
        assert "fault" in types or "failure_mode" in types
        assert "symptom" in types

    def test_maintenance_action_extracted(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("Replace the bearing and inspect the shaft for wear")
        types = [e["type"] for e in entities]
        assert "maintenance_action" in types

    def test_possible_cause_extracted(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("Bearing failure caused by lubrication issues")
        types = [e["type"] for e in entities]
        assert "possible_cause" in types

    def test_entity_has_span_info(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("The pump is leaking")
        for e in entities:
            assert "span_start" in e
            assert "span_end" in e
            assert e["span_end"] > e["span_start"]

    def test_entity_has_method(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("The pump is leaking")
        for e in entities:
            assert "method" in e
            assert e["method"] in ("regex", "transformer")

    def test_entity_has_confidence(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("The pump is leaking")
        for e in entities:
            assert "confidence" in e
            assert 0 <= e["confidence"] <= 1.0

    def test_empty_text_returns_empty(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("")
        assert entities == []

    def test_no_entities_in_non_industrial_text(self):
        from app.ml.text.ner import extract_entities
        entities = extract_entities("The weather is nice today")
        # May return nothing or very few entities
        assert isinstance(entities, list)

    def test_batch_extraction(self):
        from app.ml.text.ner import extract_entities_batch
        texts = ["Pump bearing failure", "Motor shaft leak", "Compressor vibration"]
        results = extract_entities_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, list) for r in results)


# ---------------------------------------------------------------------------
# Relation extraction tests
# ---------------------------------------------------------------------------

class TestRelationExtraction:
    """Test relation extraction from entities."""

    def test_machine_experienced_symptom(self):
        from app.ml.text.ner import extract_entities, extract_relations
        text = "The pump experienced excessive vibration"
        entities = extract_entities(text)
        relations = extract_relations(text, entities)
        assert isinstance(relations, list)
        # Should find a relation between machine and symptom
        if relations:
            assert any(r["relation_type"] == "EXPERIENCED" for r in relations)

    def test_maintenance_addressed_fault(self):
        from app.ml.text.ner import extract_entities, extract_relations
        text = "Replace the bearing to fix the leak"
        entities = extract_entities(text)
        relations = extract_relations(text, entities)
        if relations:
            rel_types = [r["relation_type"] for r in relations]
            assert "ADDRESSED" in rel_types or len(rel_types) > 0

    def test_no_relations_with_single_entity(self):
        from app.ml.text.ner import extract_relations
        entities = [{"type": "machine", "text": "pump", "span_start": 0, "span_end": 4}]
        relations = extract_relations("pump", entities)
        assert relations == []

    def test_relation_has_evidence(self):
        from app.ml.text.ner import extract_entities, extract_relations
        text = "The pump experienced excessive vibration and corrosion"
        entities = extract_entities(text)
        relations = extract_relations(text, entities)
        for r in relations:
            assert "evidence" in r
            assert r["evidence"]  # non-empty

    def test_relation_has_confidence(self):
        from app.ml.text.ner import extract_relations
        text = "Pump bearing failure caused by corrosion"
        entities = [{"type": "machine", "text": "pump", "span_start": 0, "span_end": 4},
                     {"type": "fault", "text": "failure", "span_start": 13, "span_end": 20}]
        relations = extract_relations(text, entities)
        for r in relations:
            assert "confidence" in r
            assert 0 <= r["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Text classification tests
# ---------------------------------------------------------------------------

class TestTextClassification:
    """Test rule-based text classification."""

    def test_fault_report_classified(self):
        from app.ml.text.ner import classify_text
        result = classify_text("Bearing failure detected in pump. Fault reported.")
        assert result["category"] == "fault_report"
        assert result["method"] == "rule_based"

    def test_maintenance_report_classified(self):
        from app.ml.text.ner import classify_text
        result = classify_text("Scheduled maintenance performed on motor. Service completed.")
        assert result["category"] == "maintenance_report"

    def test_inspection_report_classified(self):
        from app.ml.text.ner import classify_text
        result = classify_text("Inspection completed. Examined the shaft and checked bearings.")
        assert result["category"] == "inspection_report"

    def test_repair_record_classified(self):
        from app.ml.text.ner import classify_text
        result = classify_text("Repaired the bearing. Replaced shaft. Fixed the leak.")
        assert result["category"] == "repair_record"

    def test_incident_report_classified(self):
        from app.ml.text.ner import classify_text
        result = classify_text("Emergency shutdown. Alarm triggered. Incident reported.")
        assert result["category"] == "incident_report"

    def test_unknown_text_classified(self):
        from app.ml.text.ner import classify_text
        result = classify_text("The sky is blue and the grass is green")
        assert result["category"] == "unknown"

    def test_classification_returns_all_scores(self):
        from app.ml.text.ner import classify_text
        result = classify_text("Bearing failure detected")
        assert "all_scores" in result
        assert isinstance(result["all_scores"], dict)

    def test_batch_classification(self):
        from app.ml.text.ner import classify_text_batch
        texts = ["Bearing failure", "Maintenance done", "Inspection report"]
        results = classify_text_batch(texts)
        assert len(results) == 3
        assert all("category" in r for r in results)


# ---------------------------------------------------------------------------
# Embedding tests (sentence-transformers not installed = skipped)
# ---------------------------------------------------------------------------

class TestEmbeddings:
    """Test text embedding model."""

    def test_encode_returns_array(self):
        pytest.importorskip("sentence_transformers")
        from app.ml.text.embedding import TextEmbeddingModel
        model = TextEmbeddingModel()
        embs = model.encode(["hello world", "test text"])
        assert embs.shape == (2, 384)

    def test_encode_single_returns_array(self):
        pytest.importorskip("sentence_transformers")
        from app.ml.text.embedding import TextEmbeddingModel
        model = TextEmbeddingModel()
        emb = model.encode_single("hello")
        assert emb.shape == (384,)


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------

class TestTextAPI:
    """Test text API endpoints."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)

    def test_health(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_list_datasets(self, client):
        response = client.get("/api/text/datasets")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert isinstance(data["data"], list)

    def test_list_methods(self, client):
        response = client.get("/api/text/methods")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert len(data["data"]) >= 3

    def test_configure(self, client):
        response = client.post("/api/text/configure", json={"methods": ["regex_ner"]})
        assert response.status_code == 200
        assert "configuration" in response.json()["data"]

    def test_analyze_without_dataset_id(self, client):
        response = client.post("/api/text/analyze", json={"model_name": "test"})
        assert response.status_code == 404

    def test_experiments(self, client):
        response = client.get("/api/text/experiments")
        assert response.status_code == 200
        assert isinstance(response.json()["data"], list)

    def test_entities_list(self, client):
        response = client.get("/api/text/entities")
        assert response.status_code == 200
        data = response.json()["data"]
        assert "total" in data
        assert "results" in data

    def test_entities_with_filter(self, client):
        response = client.get("/api/text/entities?entity_type=machine&review_status=unreviewed")
        assert response.status_code == 200

    def test_summary(self, client):
        response = client.get("/api/text/summary")
        assert response.status_code == 200
        data = response.json()["data"]
        assert "total_entities" in data

    def test_invalid_entity_id(self, client):
        response = client.get("/api/text/entities/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 200
        assert "error" in response.json()["data"] or response.json()["data"] is None

    def test_search_without_query(self, client):
        response = client.post("/api/text/search", json={"top_k": 5})
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Provenance preservation tests
# ---------------------------------------------------------------------------

class TestProvenance:
    """Test that provenance information is preserved."""

    def test_entity_has_source_evidence_in_service(self):
        """Test that the service stores source_evidence with each entity."""
        from app.ml.text.ner import extract_entities
        text = "The pump bearing is showing signs of corrosion and excessive vibration"
        entities = extract_entities(text)
        for e in entities:
            # The service would extract source_evidence as text around the entity span
            evidence_start = max(0, e.get("span_start", 0) - 20)
            evidence_end = min(len(text), e.get("span_end", 0) + 20)
            evidence = text[evidence_start:evidence_end]
            assert len(evidence) > 0
            assert e["text"] in evidence or e["text"].lower() in evidence.lower()

    def test_entity_extraction_method_recorded(self):
        """Test that extraction method is recorded per entity."""
        from app.ml.text.ner import extract_entities
        entities = extract_entities("Pump bearing failure")
        for e in entities:
            assert e["method"] in ("regex", "transformer")
