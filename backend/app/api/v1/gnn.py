"""GNN training, graph preparation, model management, and analysis endpoints.

All endpoints follow the { status, data, error } envelope pattern.
Long-running operations (training) use FastAPI BackgroundTasks.

Scientific integrity:
  - Training is disabled when insufficient valid labels exist
  - Exploratory results are always clearly labelled
  - Uncalibrated scores are never presented as probabilities
"""

from fastapi import APIRouter, Depends, BackgroundTasks
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.db.id_helpers import validate_id
from app.services.gnn_service import (
    rank_root_causes,
    train_gnn_model,
    list_gnn_experiments,
    get_gnn_experiment,
    get_gnn_model_runs,
    get_candidate_detail,
    describe_graph_for_gnn,
)
from app.ml.graph.gnn_models import list_architectures

router = APIRouter()


# ---------------------------------------------------------------------------
# Graph preparation / description
# ---------------------------------------------------------------------------

@router.get("/graph/summary")
async def gnn_graph_summary(
    analysis_id: str = None,
    db: Session = Depends(get_db),
):
    """Describe graph readiness for GNN processing.

    Returns feature composition, node/edge counts, label availability,
    and architecture compatibility.
    """
    if not analysis_id:
        return create_response({
            "message": "Provide analysis_id to describe the graph.",
            "analysis_id": None,
        })
    result = describe_graph_for_gnn(db, analysis_id)
    return create_response(result)


# ---------------------------------------------------------------------------
# Model / architecture information
# ---------------------------------------------------------------------------

@router.get("/models")
async def list_gnn_models(db: Session = Depends(get_db)):
    """List available GNN architectures and completed model runs."""
    architectures = list_architectures()
    model_runs = get_gnn_model_runs(db)
    return create_response({
        "architectures": architectures,
        "model_runs": model_runs,
        "n_model_runs": len(model_runs),
    })


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@router.post("/train")
async def train_gnn_endpoint(
    body: dict,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Launch GNN training for a knowledge graph.

    Body:
      analysis_id (required): UUID of the graph analysis to train on
      model_name: "gcn" | "graphsage" | "gat" (default: "gcn")
      hidden_channels: int (default: 64)
      n_epochs: int (default: 50)
      lr: float (default: 0.01)
      dropout: float (default: 0.5)
      seed: int (default: 42)
      test_split: float (default: 0.2)
      val_split: float (default: 0.2)

    Training requires ≥10 labelled nodes. The 'root_cause_label' column must be
    mapped in the dataset column mapping.

    Returns experiment_id immediately. Poll GET /api/gnn/experiments/{id} for status.
    """
    analysis_id = body.get("analysis_id")
    if not analysis_id:
        raise ValidationError("analysis_id is required")

    model_name = body.get("model_name", "gcn")
    if model_name not in ("gcn", "graphsage", "gat", "graph_sage"):
        raise ValidationError(
            f"Invalid model_name '{model_name}'. Must be one of: gcn, graphsage, gat"
        )

    result = train_gnn_model(
        db=db,
        analysis_id=analysis_id,
        model_name=model_name,
        hidden_channels=int(body.get("hidden_channels", 64)),
        n_epochs=int(body.get("n_epochs", 50)),
        lr=float(body.get("lr", 0.01)),
        dropout=float(body.get("dropout", 0.5)),
        seed=int(body.get("seed", 42)),
        test_split=float(body.get("test_split", 0.2)),
        val_split=float(body.get("val_split", 0.2)),
    )
    return create_response(result)


@router.get("/experiments")
async def list_experiments(
    analysis_id: str = None,
    db: Session = Depends(get_db),
):
    """List GNN training experiments."""
    return create_response(list_gnn_experiments(db, analysis_id=analysis_id))


@router.get("/experiments/{experiment_id}")
async def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    """Get a single GNN experiment with metrics and training history."""
    exp = get_gnn_experiment(db, experiment_id)
    if exp is None:
        raise NotFoundError(f"Experiment {experiment_id} not found")
    return create_response(exp)


# ---------------------------------------------------------------------------
# Candidate generation and ranking
# ---------------------------------------------------------------------------

@router.post("/analyze")
async def run_gnn_analysis(
    body: dict,
    db: Session = Depends(get_db),
):
    """Run root-cause analysis on a knowledge graph.

    Body:
      analysis_id (required): UUID of graph analysis
      model_name: "exploratory" | "gcn" | "graphsage" | "gat" (default: "exploratory")
      top_k: int (default: 10)

    All candidates are returned with verification_status="hypothetical".
    DISCLAIMER: Results are model-generated hypotheses, not confirmed root causes.
    """
    analysis_id = body.get("analysis_id")
    if not analysis_id:
        raise ValidationError("analysis_id is required")

    model_name = body.get("model_name", "exploratory")
    top_k = int(body.get("top_k", 10))

    result = rank_root_causes(db, analysis_id, model_name, top_k)
    return create_response(result)


@router.get("/results")
async def list_gnn_results(
    analysis_id: str = None,
    db: Session = Depends(get_db),
):
    """List root-cause candidate results.

    Optionally filter by analysis_id.
    """
    if analysis_id:
        return create_response(get_candidate_detail(db, analysis_id))

    # Return all candidates if no filter
    from app.db.models.analysis import RootCauseCandidate
    from app.services.gnn_service import _serialize_candidate
    candidates = (
        db.query(RootCauseCandidate)
        .order_by(RootCauseCandidate.created_at.desc())
        .limit(200)
        .all()
    )
    return create_response({
        "n_candidates": len(candidates),
        "candidates": [_serialize_candidate(c) for c in candidates],
    })


@router.get("/results/{analysis_id}")
async def get_gnn_result(analysis_id: str, db: Session = Depends(get_db)):
    """Get root-cause candidates for a specific analysis."""
    return create_response(get_candidate_detail(db, analysis_id))


@router.get("/results/{analysis_id}/evidence")
async def get_candidate_evidence(analysis_id: str, db: Session = Depends(get_db)):
    """Get full evidence detail for all candidates in an analysis."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.analysis import RootCauseCandidate
    from app.services.gnn_service import _serialize_candidate
    candidates = (
        db.query(RootCauseCandidate)
        .filter(RootCauseCandidate.analysis_id == aid)
        .order_by(RootCauseCandidate.rank)
        .all()
    )
    if not candidates:
        raise NotFoundError(f"No candidates found for analysis {analysis_id}")

    return create_response({
        "analysis_id": analysis_id,
        "n_candidates": len(candidates),
        "candidates": [_serialize_candidate(c) for c in candidates],
        "disclaimer": (
            "These results are model-generated root-cause hypotheses "
            "and require engineering verification."
        ),
    })
