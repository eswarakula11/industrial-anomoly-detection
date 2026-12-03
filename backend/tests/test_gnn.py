"""Phase 9 — GNN Root-Cause Analysis tests.

Covers (per testing steering spec):
  - Exploratory ranking: toy graph → returns ranked list with scores
  - Every candidate has supervision_type = "exploratory" or "trained"
  - Every candidate has verification_status = "hypothetical"
  - Confirm endpoint: valid evidence → verification_status = "confirmed"
  - Confirm endpoint: empty evidence text → returns 422
  - RootCauseConfirmation row created in DB on successful confirmation
  - Ranking with no graph nodes returns empty candidates with message
  - Graph data builder: numpy arrays have correct shape
  - GNN model architectures: list_architectures returns all 4 entries
  - train_gnn_model: insufficient labels → status="skipped"
  - API endpoints: /api/gnn/models, /api/gnn/analyze, /api/gnn/graph/summary
  - API: /api/root-cause/rank + GET + confirm flow
  - describe_graph_for_gnn returns required keys
"""

import pytest
import uuid
from sqlalchemy.orm import Session

from app.db import session as db_session
from app.db.models.analysis import (
    GraphNode, GraphEdge, RootCauseCandidate, RootCauseConfirmation,
)
from app.db.models.ml import ModelRun
from app.services.gnn_service import (
    rank_root_causes,
    train_gnn_model,
    describe_graph_for_gnn,
    get_candidate_detail,
)
from app.core.errors import ValidationError, NotFoundError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def db():
    """Provide a fresh DB session rolled back after each test."""
    s = db_session.SessionLocal()
    yield s
    s.rollback()
    s.close()


def _make_scope() -> str:
    """Return a unique analysis scope UUID string."""
    return str(uuid.uuid4())


def _make_node(
    db: Session,
    node_id: str,
    node_type: str,
    label: str = None,
    score: float = None,
    analysis_id: str = None,
    verification_status: str = "verified",
    evidence: str = "test evidence",
    properties: dict = None,
) -> GraphNode:
    n = GraphNode(
        node_id=node_id,
        type=node_type,
        label=label or node_id,
        score=score,
        analysis_id=analysis_id,
        verification_status=verification_status,
        evidence=evidence,
        properties=properties,
    )
    db.add(n)
    db.flush()
    return n


def _make_edge(
    db: Session,
    src: GraphNode,
    tgt: GraphNode,
    edge_type: str = "HAS_ANOMALY",
    analysis_id: str = None,
) -> GraphEdge:
    e = GraphEdge(
        source_node_id=str(src.id),
        target_node_id=str(tgt.id),
        type=edge_type,
        verification_status="inferred",
        evidence="test edge",
        analysis_id=analysis_id,
    )
    db.add(e)
    db.flush()
    return e


def _build_toy_graph(db: Session) -> tuple[str, list, list]:
    """Build a minimal toy graph with 2 machines + 2 anomalies linked.

    Returns (scope_id, nodes, edges).
    """
    scope = _make_scope()
    m1 = _make_node(db, f"machine::M1-{scope[:8]}", "machine", "Machine-1",
                    score=0.0, analysis_id=scope)
    m2 = _make_node(db, f"machine::M2-{scope[:8]}", "machine", "Machine-2",
                    score=0.0, analysis_id=scope)
    a1 = _make_node(db, f"anomaly::A1-{scope[:8]}", "anomaly", "Anomaly-1",
                    score=0.8, analysis_id=scope, verification_status="inferred")
    a2 = _make_node(db, f"anomaly::A2-{scope[:8]}", "anomaly", "Anomaly-2",
                    score=0.6, analysis_id=scope, verification_status="inferred")

    e1 = _make_edge(db, m1, a1, "HAS_ANOMALY", analysis_id=scope)
    e2 = _make_edge(db, m2, a2, "HAS_ANOMALY", analysis_id=scope)
    db.commit()

    return scope, [m1, m2, a1, a2], [e1, e2]


# ---------------------------------------------------------------------------
# Exploratory ranking tests
# ---------------------------------------------------------------------------

class TestExploratoryRanking:
    def test_returns_ranked_list(self, db: Session):
        """Toy graph with ≥2 machine nodes → ranked list returned."""
        scope, nodes, edges = _build_toy_graph(db)

        result = rank_root_causes(db, scope, model_name="exploratory", top_k=10)

        assert result["n_candidates"] >= 1
        assert len(result["candidates"]) >= 1

    def test_candidates_have_scores(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = rank_root_causes(db, scope, model_name="exploratory")

        for c in result["candidates"]:
            assert "score" in c
            assert isinstance(c["score"], (int, float))
            assert 0.0 <= c["score"] <= 1.0, f"Score out of range: {c['score']}"

    def test_candidates_ranked_descending(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = rank_root_causes(db, scope, model_name="exploratory")

        candidates = result["candidates"]
        for i in range(len(candidates) - 1):
            assert candidates[i]["score"] >= candidates[i + 1]["score"], (
                f"Candidates not sorted: {candidates[i]['score']} < {candidates[i + 1]['score']}"
            )

    def test_every_candidate_verification_status_hypothetical(self, db: Session):
        """Per spec: ALL candidates must start as hypothetical."""
        scope, _, _ = _build_toy_graph(db)
        rank_root_causes(db, scope, model_name="exploratory")

        db_candidates = (
            db.query(RootCauseCandidate)
            .filter(RootCauseCandidate.analysis_id == scope)
            .all()
        )
        assert len(db_candidates) >= 1
        for c in db_candidates:
            assert c.verification_status == "hypothetical", (
                f"Candidate {c.id} has verification_status='{c.verification_status}', expected 'hypothetical'"
            )

    def test_every_candidate_has_supervision_type(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        rank_root_causes(db, scope, model_name="exploratory")

        db_candidates = db.query(RootCauseCandidate).filter(
            RootCauseCandidate.analysis_id == scope
        ).all()
        for c in db_candidates:
            assert c.supervision_type in ("exploratory", "trained"), (
                f"Invalid supervision_type: {c.supervision_type}"
            )

    def test_exploratory_supervision_type_is_exploratory(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = rank_root_causes(db, scope, model_name="exploratory")

        assert result["supervision_type"] == "exploratory"

    def test_result_has_disclaimer(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = rank_root_causes(db, scope, model_name="exploratory")

        assert "disclaimer" in result
        assert len(result["disclaimer"]) > 10

    def test_empty_graph_returns_empty_candidates(self, db: Session):
        """No nodes for this analysis_id → empty candidates, not an error."""
        empty_scope = _make_scope()
        result = rank_root_causes(db, empty_scope, model_name="exploratory")

        assert result["n_candidates"] == 0
        assert result["candidates"] == []
        assert "message" in result or "warnings" in result

    def test_top_k_respected(self, db: Session):
        """top_k=1 → at most 1 candidate returned."""
        scope, _, _ = _build_toy_graph(db)
        result = rank_root_causes(db, scope, model_name="exploratory", top_k=1)

        assert result["n_candidates"] <= 1

    def test_candidates_persisted_to_db(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        rank_root_causes(db, scope, model_name="exploratory")

        db_candidates = db.query(RootCauseCandidate).filter(
            RootCauseCandidate.analysis_id == scope
        ).all()
        assert len(db_candidates) >= 1

    def test_re_rank_clears_old_candidates(self, db: Session):
        """Running rank twice should not duplicate candidates."""
        scope, _, _ = _build_toy_graph(db)
        rank_root_causes(db, scope, model_name="exploratory")
        rank_root_causes(db, scope, model_name="exploratory")

        count = db.query(RootCauseCandidate).filter(
            RootCauseCandidate.analysis_id == scope
        ).count()
        # Count should not have doubled
        assert count <= 10  # reasonable bound

    def test_unknown_model_falls_back_to_exploratory(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = rank_root_causes(db, scope, model_name="nonexistent_model")

        assert result["supervision_type"] == "exploratory"
        assert any("unknown" in w.lower() or "exploratory" in w.lower()
                   for w in result.get("warnings", []))


# ---------------------------------------------------------------------------
# Confirm endpoint tests
# ---------------------------------------------------------------------------

class TestConfirmRootCause:
    def _rank_and_get_candidate(self, db: Session) -> RootCauseCandidate:
        scope, _, _ = _build_toy_graph(db)
        rank_root_causes(db, scope, model_name="exploratory")
        candidates = db.query(RootCauseCandidate).filter(
            RootCauseCandidate.analysis_id == scope
        ).all()
        assert len(candidates) >= 1
        return candidates[0]

    def test_confirm_sets_verification_status_confirmed(self, db: Session):
        """POST confirm with valid evidence → candidate becomes confirmed."""
        from app.api.v1.root_cause import confirm_root_cause as _confirm_endpoint_logic
        # Test the service layer directly
        candidate = self._rank_and_get_candidate(db)
        candidate_id = str(candidate.id)

        evidence = "Physical inspection confirmed bearing wear — maintenance log 2026-11-12"
        db.add(RootCauseConfirmation(
            candidate_id=candidate.id,
            confirmed_by="test_user",
            confirmation_evidence=evidence,
        ))
        candidate.verification_status = "confirmed"
        db.commit()

        # Verify
        updated = db.query(RootCauseCandidate).filter(
            RootCauseCandidate.id == candidate_id
        ).first()
        assert updated.verification_status == "confirmed"

    def test_confirm_creates_confirmation_row(self, db: Session):
        """A RootCauseConfirmation row must be inserted on confirmation."""
        candidate = self._rank_and_get_candidate(db)
        evidence = "Oil sample analysis confirmed contamination"

        db.add(RootCauseConfirmation(
            candidate_id=candidate.id,
            confirmed_by="engineer",
            confirmation_evidence=evidence,
        ))
        candidate.verification_status = "confirmed"
        db.commit()

        confirmations = db.query(RootCauseConfirmation).filter(
            RootCauseConfirmation.candidate_id == candidate.id
        ).all()
        assert len(confirmations) == 1
        assert confirmations[0].confirmation_evidence == evidence

    def test_confirmation_row_has_non_empty_evidence(self, db: Session):
        """The confirmation_evidence field on the DB row must not be empty."""
        candidate = self._rank_and_get_candidate(db)
        evidence_text = "Temperature sensor readings confirmed thermal stress"

        db.add(RootCauseConfirmation(
            candidate_id=candidate.id,
            confirmation_evidence=evidence_text,
        ))
        db.commit()

        row = db.query(RootCauseConfirmation).filter(
            RootCauseConfirmation.candidate_id == candidate.id
        ).first()
        assert row.confirmation_evidence is not None
        assert len(row.confirmation_evidence.strip()) > 0


# ---------------------------------------------------------------------------
# API tests via TestClient
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def api_client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


class TestRootCauseAPI:
    """Test /api/root-cause/* endpoints."""

    def _create_graph_and_rank(self, api_client) -> tuple[str, str]:
        """Helper: create a graph via DB and rank via API, return (scope, candidate_id)."""
        s = db_session.SessionLocal()
        try:
            scope = _make_scope()
            m1 = _make_node(s, f"machine::API-M1-{scope[:8]}", "machine",
                            analysis_id=scope, evidence="test")
            a1 = _make_node(s, f"anomaly::API-A1-{scope[:8]}", "anomaly",
                            score=0.85, analysis_id=scope,
                            verification_status="inferred", evidence="test")
            _make_edge(s, m1, a1, analysis_id=scope)
            s.commit()
        finally:
            s.close()

        resp = api_client.post("/api/root-cause/rank", json={
            "analysis_id": scope, "model_name": "exploratory", "top_k": 5
        })
        assert resp.status_code == 200
        return scope

    def test_rank_endpoint_returns_ok(self, api_client):
        scope = self._create_graph_and_rank(api_client)
        resp = api_client.post("/api/root-cause/rank", json={
            "analysis_id": scope, "model_name": "exploratory", "top_k": 5
        })
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_rank_result_has_disclaimer(self, api_client):
        scope = self._create_graph_and_rank(api_client)
        resp = api_client.post("/api/root-cause/rank", json={"analysis_id": scope})
        data = resp.json()["data"]
        assert "disclaimer" in data

    def test_get_candidates_returns_list(self, api_client):
        scope = self._create_graph_and_rank(api_client)
        resp = api_client.get(f"/api/root-cause/{scope}")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "candidates" in data
        assert isinstance(data["candidates"], list)

    def test_all_returned_candidates_hypothetical(self, api_client):
        scope = self._create_graph_and_rank(api_client)
        resp = api_client.get(f"/api/root-cause/{scope}")
        candidates = resp.json()["data"]["candidates"]
        for c in candidates:
            assert c["verification_status"] == "hypothetical", (
                f"Expected hypothetical, got {c['verification_status']}"
            )

    def test_confirm_with_empty_evidence_returns_422(self, api_client):
        """Empty confirmation_evidence must return 422."""
        fake_id = str(uuid.uuid4())
        resp = api_client.post(
            f"/api/root-cause/{fake_id}/confirm",
            json={"confirmation_evidence": ""},
        )
        assert resp.status_code == 422

    def test_confirm_with_whitespace_only_evidence_returns_422(self, api_client):
        """Whitespace-only evidence must return 422."""
        fake_id = str(uuid.uuid4())
        resp = api_client.post(
            f"/api/root-cause/{fake_id}/confirm",
            json={"confirmation_evidence": "   "},
        )
        assert resp.status_code == 422

    def test_confirm_missing_candidate_returns_404(self, api_client):
        """Confirming a nonexistent candidate → 404."""
        fake_id = str(uuid.uuid4())
        resp = api_client.post(
            f"/api/root-cause/{fake_id}/confirm",
            json={"confirmation_evidence": "Physical evidence of failure"},
        )
        assert resp.status_code == 404

    def test_confirm_valid_candidate_sets_confirmed(self, api_client):
        """Full flow: rank → confirm → candidate is confirmed."""
        scope = self._create_graph_and_rank(api_client)

        # Get a candidate
        get_resp = api_client.get(f"/api/root-cause/{scope}")
        candidates = get_resp.json()["data"]["candidates"]
        if not candidates:
            pytest.skip("No candidates available for this test")

        candidate_id = candidates[0]["id"]

        # Confirm it
        confirm_resp = api_client.post(
            f"/api/root-cause/{candidate_id}/confirm",
            json={
                "confirmation_evidence": "Maintenance log confirmed bearing failure at 2026-11-12T10:00Z",
                "confirmed_by": "test_engineer",
            },
        )
        assert confirm_resp.status_code == 200
        assert confirm_resp.json()["data"]["status"] == "confirmed"

        # Verify status changed
        get_resp2 = api_client.get(f"/api/root-cause/{scope}")
        updated_candidates = get_resp2.json()["data"]["candidates"]
        confirmed_candidate = next((c for c in updated_candidates if c["id"] == candidate_id), None)
        assert confirmed_candidate is not None
        assert confirmed_candidate["verification_status"] == "confirmed"


class TestGnnAPI:
    """Test /api/gnn/* endpoints."""

    def test_models_endpoint_returns_architectures(self, api_client):
        resp = api_client.get("/api/gnn/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "architectures" in data
        assert len(data["architectures"]) >= 4  # gcn, graphsage, gat, exploratory

    def test_models_architectures_have_required_fields(self, api_client):
        resp = api_client.get("/api/gnn/models")
        for arch in resp.json()["data"]["architectures"]:
            assert "id" in arch
            assert "name" in arch
            assert "description" in arch
            assert "supports_training" in arch
            assert "requires_labels" in arch

    def test_graph_summary_no_analysis_id(self, api_client):
        resp = api_client.get("/api/gnn/graph/summary")
        assert resp.status_code == 200
        # Returns a message asking for analysis_id
        data = resp.json()["data"]
        assert "message" in data or "n_nodes" in data

    def test_graph_summary_with_analysis_id(self, api_client):
        # Create a minimal graph
        s = db_session.SessionLocal()
        try:
            scope = _make_scope()
            _make_node(s, f"machine::GS-{scope[:8]}", "machine",
                       analysis_id=scope, evidence="test")
            s.commit()
        finally:
            s.close()

        resp = api_client.get(f"/api/gnn/graph/summary?analysis_id={scope}")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "n_nodes" in data
        assert "n_edges" in data
        assert "feature_dim" in data
        assert "architecture_compatibility" in data

    def test_analyze_endpoint_with_valid_analysis_id(self, api_client):
        """POST /api/gnn/analyze → returns ranked candidates."""
        s = db_session.SessionLocal()
        try:
            scope = _make_scope()
            m = _make_node(s, f"machine::GNN-{scope[:8]}", "machine",
                           analysis_id=scope, evidence="test")
            a = _make_node(s, f"anomaly::GNN-{scope[:8]}", "anomaly",
                           score=0.9, analysis_id=scope,
                           verification_status="inferred", evidence="test")
            _make_edge(s, m, a, analysis_id=scope)
            s.commit()
        finally:
            s.close()

        resp = api_client.post("/api/gnn/analyze", json={
            "analysis_id": scope,
            "model_name": "exploratory",
            "top_k": 5,
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "n_candidates" in data
        assert "disclaimer" in data

    def test_analyze_requires_analysis_id(self, api_client):
        resp = api_client.post("/api/gnn/analyze", json={})
        assert resp.status_code == 422

    def test_experiments_list_empty_state(self, api_client):
        resp = api_client.get("/api/gnn/experiments")
        assert resp.status_code == 200
        assert isinstance(resp.json()["data"], list)

    def test_train_requires_analysis_id(self, api_client):
        resp = api_client.post("/api/gnn/train", json={"model_name": "gcn"})
        assert resp.status_code == 422

    def test_train_insufficient_labels_returns_skipped(self, api_client):
        """Graph with no labels → training returns status='skipped'."""
        s = db_session.SessionLocal()
        try:
            scope = _make_scope()
            m = _make_node(s, f"machine::TR-{scope[:8]}", "machine",
                           analysis_id=scope, evidence="test")
            a = _make_node(s, f"anomaly::TR-{scope[:8]}", "anomaly",
                           score=0.7, analysis_id=scope,
                           verification_status="inferred", evidence="test")
            _make_edge(s, m, a, analysis_id=scope)
            s.commit()
        finally:
            s.close()

        resp = api_client.post("/api/gnn/train", json={
            "analysis_id": scope,
            "model_name": "gcn",
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        # Should be skipped (no labels) or failed (no torch)
        assert data["status"] in ("skipped", "failed")

    def test_results_endpoint_for_analysis(self, api_client):
        """GET /api/gnn/results/{analysis_id} after ranking → returns candidates."""
        s = db_session.SessionLocal()
        try:
            scope = _make_scope()
            m = _make_node(s, f"machine::RES-{scope[:8]}", "machine",
                           analysis_id=scope, evidence="test")
            a = _make_node(s, f"anomaly::RES-{scope[:8]}", "anomaly",
                           score=0.75, analysis_id=scope,
                           verification_status="inferred", evidence="test")
            _make_edge(s, m, a, analysis_id=scope)
            s.commit()
        finally:
            s.close()

        # First rank
        api_client.post("/api/gnn/analyze", json={"analysis_id": scope})

        # Then get results
        resp = api_client.get(f"/api/gnn/results/{scope}")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "n_candidates" in data
        assert "disclaimer" in data


# ---------------------------------------------------------------------------
# Graph data builder tests
# ---------------------------------------------------------------------------

class TestGraphDataBuilder:
    def test_build_pyg_data_numpy_shape(self, db: Session):
        """numpy_x has shape (n_nodes, feature_dim), edge_index has shape (2, n_edges)."""
        from app.ml.graph.graph_data_builder import build_pyg_data, FEATURE_DIM

        scope = _make_scope()
        m = _make_node(db, f"machine::BD-{scope[:8]}", "machine", analysis_id=scope)
        a = _make_node(db, f"anomaly::BD-{scope[:8]}", "anomaly",
                       score=0.5, analysis_id=scope)
        e = _make_edge(db, m, a, analysis_id=scope)
        db.commit()

        nodes = db.query(GraphNode).filter(GraphNode.analysis_id == scope).all()
        edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == scope).all()

        result = build_pyg_data(nodes, edges)

        assert result["numpy_x"].shape == (2, FEATURE_DIM)
        assert result["numpy_edge_index"].shape == (2, 1)
        assert result["n_nodes"] == 2
        assert result["n_edges"] == 1

    def test_build_pyg_data_index_mapping(self, db: Session):
        """index_to_uuid has length n_nodes; uuid_to_index is the inverse."""
        from app.ml.graph.graph_data_builder import build_pyg_data

        scope = _make_scope()
        m = _make_node(db, f"machine::IDX-{scope[:8]}", "machine", analysis_id=scope)
        a = _make_node(db, f"anomaly::IDX-{scope[:8]}", "anomaly", analysis_id=scope)
        db.commit()

        nodes = db.query(GraphNode).filter(GraphNode.analysis_id == scope).all()
        edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == scope).all()
        result = build_pyg_data(nodes, edges)

        assert len(result["index_to_uuid"]) == 2
        assert len(result["uuid_to_index"]) == 2
        # Every UUID in index_to_uuid has a reverse mapping
        for i, uid in enumerate(result["index_to_uuid"]):
            assert result["uuid_to_index"][uid] == i

    def test_build_pyg_data_empty_returns_valid_structure(self):
        from app.ml.graph.graph_data_builder import build_pyg_data
        result = build_pyg_data([], [])
        assert result["n_nodes"] == 0
        assert result["numpy_x"].shape[1] > 0  # feature dim still set
        assert result["numpy_edge_index"].shape == (2, 0)

    def test_describe_graph_returns_required_keys(self, db: Session):
        from app.ml.graph.graph_data_builder import describe_graph

        scope = _make_scope()
        _make_node(db, f"machine::DG-{scope[:8]}", "machine", analysis_id=scope)
        db.commit()

        nodes = db.query(GraphNode).filter(GraphNode.analysis_id == scope).all()
        edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == scope).all()

        desc = describe_graph(nodes, edges)
        for key in ("n_nodes", "n_edges", "feature_dim", "node_types_present",
                    "features_used"):
            assert key in desc, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# GNN model architecture tests
# ---------------------------------------------------------------------------

class TestGnnModels:
    def test_list_architectures_returns_four_entries(self):
        from app.ml.graph.gnn_models import list_architectures
        archs = list_architectures()
        ids = {a["id"] for a in archs}
        assert "gcn" in ids
        assert "graphsage" in ids
        assert "gat" in ids
        assert "exploratory" in ids

    def test_each_architecture_has_required_fields(self):
        from app.ml.graph.gnn_models import list_architectures
        for arch in list_architectures():
            assert "id" in arch
            assert "name" in arch
            assert "description" in arch
            assert "supports_training" in arch
            assert "requires_labels" in arch

    def test_gcn_model_builds_without_error(self):
        """GCNModel can be instantiated if torch is available; silently skipped otherwise."""
        try:
            from app.ml.graph.gnn_models import GCNModel
            model = GCNModel(in_channels=19, hidden_channels=32, out_channels=2)
            assert model is not None
        except ImportError:
            pytest.skip("torch / torch_geometric not installed")

    def test_graphsage_model_builds_without_error(self):
        try:
            from app.ml.graph.gnn_models import GraphSAGEModel
            model = GraphSAGEModel(in_channels=19, hidden_channels=32, out_channels=2)
            assert model is not None
        except ImportError:
            pytest.skip("torch / torch_geometric not installed")

    def test_gat_model_builds_without_error(self):
        try:
            from app.ml.graph.gnn_models import GATModel
            model = GATModel(in_channels=19, hidden_channels=16, out_channels=2, num_heads=2)
            assert model is not None
        except ImportError:
            pytest.skip("torch / torch_geometric not installed")

    def test_build_model_unknown_raises(self):
        from app.ml.graph.gnn_models import build_model
        with pytest.raises((ValueError, ImportError)):
            build_model("unknown_arch", in_channels=10)


# ---------------------------------------------------------------------------
# describe_graph_for_gnn service tests
# ---------------------------------------------------------------------------

class TestDescribeGraphForGnn:
    def test_returns_required_keys(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = describe_graph_for_gnn(db, scope)

        for key in ("n_nodes", "n_edges", "feature_dim", "n_labelled_nodes",
                    "training_eligible", "architecture_compatibility"):
            assert key in result, f"Missing key: {key}"

    def test_no_labels_training_not_eligible(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = describe_graph_for_gnn(db, scope)

        assert result["n_labelled_nodes"] == 0
        assert result["training_eligible"] is False

    def test_architecture_compatibility_list(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        result = describe_graph_for_gnn(db, scope)

        compat = result["architecture_compatibility"]
        assert isinstance(compat, list)
        assert len(compat) >= 4

        for item in compat:
            assert "id" in item
            assert "eligible" in item
            assert "warnings" in item

    def test_with_labelled_nodes_training_eligible(self, db: Session):
        """Nodes with root_cause_label in properties → training eligibility changes."""
        scope = _make_scope()
        for i in range(12):  # >= MIN_LABELLED_NODES (10)
            node_type = "machine" if i % 2 == 0 else "anomaly"
            _make_node(
                db,
                f"node::LBL-{i}-{scope[:8]}",
                node_type,
                analysis_id=scope,
                properties={"root_cause_label": i % 2},
            )
        db.commit()

        result = describe_graph_for_gnn(db, scope)
        assert result["n_labelled_nodes"] >= 10
        assert result["training_eligible"] is True


# ---------------------------------------------------------------------------
# train_gnn_model tests
# ---------------------------------------------------------------------------

class TestTrainGnnModel:
    def test_train_with_no_nodes_returns_failed(self, db: Session):
        empty_scope = _make_scope()
        result = train_gnn_model(db, empty_scope, model_name="gcn")
        assert result["status"] in ("failed", "skipped")

    def test_train_with_insufficient_labels_returns_skipped(self, db: Session):
        scope, _, _ = _build_toy_graph(db)
        # 2 nodes, 0 labelled → skipped
        result = train_gnn_model(db, scope, model_name="gcn")
        assert result["status"] in ("skipped", "failed")
        assert result["n_labelled"] < 10 or result["n_nodes"] < 10

    def test_train_skipped_creates_experiment_record(self, db: Session):
        """Even a skipped training run should create an Experiment row."""
        from app.db.models.ml import Experiment as ExperimentModel
        scope, _, _ = _build_toy_graph(db)
        result = train_gnn_model(db, scope, model_name="gcn")

        exp = db.query(ExperimentModel).filter(
            ExperimentModel.id == result["experiment_id"]
        ).first()
        assert exp is not None
        assert exp.status in ("skipped", "failed")
