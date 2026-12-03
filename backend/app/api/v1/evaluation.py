"""Evaluation endpoints — Phase 12.

Runs evaluation experiments, compares results, and reports evaluation status.

Scientific integrity:
  - Supervised metrics only when valid labels exist (enforced in service)
  - Training data never reported as test performance
  - Each evaluation result stored with its methodology
  - Missing labels → explicit message, not fabricated numbers
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import Optional

from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.db.id_helpers import validate_id
from app.services.evaluation_service import (
    run_evaluation,
    compare_experiments,
    get_evaluation_summary,
    compute_classification_metrics,
    compute_ranking_metrics,
)
from app.db.models.ml import Experiment

router = APIRouter()

SUPPORTED_EXPERIMENT_TYPES = [
    "sensor_classification", "sensor_anomaly",
    "image_classification", "image_anomaly",
    "text_classification",
    "graph_descriptive",
    "root_cause_ranking",
    "rag_retrieval",
    "fusion_image_sensor", "fusion_image_text", "fusion_sensor_text", "fusion_full",
    "ablation",
    "experiment_comparison",
]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

@router.get("/summary")
async def evaluation_summary(db: Session = Depends(get_db)):
    """Return summary of all completed evaluations and evaluation readiness."""
    return create_response(get_evaluation_summary(db))


@router.get("/available-experiments")
async def available_experiments(db: Session = Depends(get_db)):
    """Return available completed model runs and experiments for evaluation."""
    from app.db.models.ml import ModelRun
    model_runs = db.query(ModelRun).filter(ModelRun.status == "completed").all()
    experiments = db.query(Experiment).order_by(Experiment.created_at.desc()).limit(50).all()

    return create_response({
        "supported_experiment_types": SUPPORTED_EXPERIMENT_TYPES,
        "model_runs": [
            {
                "id": str(mr.id),
                "model_name": mr.model_name,
                "model_type": mr.model_type,
                "status": mr.status,
                "metrics": mr.metrics,
                "created_at": mr.created_at.isoformat() if mr.created_at else None,
            }
            for mr in model_runs
        ],
        "experiments": [
            {
                "id": str(e.id),
                "experiment_type": e.experiment_type,
                "model_name": e.model_name,
                "status": e.status,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in experiments
        ],
    })


# ---------------------------------------------------------------------------
# Evaluation runs
# ---------------------------------------------------------------------------

@router.post("/run")
async def run_evaluation_endpoint(body: dict, db: Session = Depends(get_db)):
    """Run an evaluation experiment.

    Body:
      experiment_type (required): one of supported experiment types
      dataset_ids: list of Dataset UUIDs
      model_name: model name string
      split_method: "random" | "temporal" (default: "random")
      split_ratio: float test fraction (default: 0.2)
      params: optional dict of experiment-specific parameters

    Scientific integrity:
      - Supervised metrics only computed when valid ground-truth labels exist
      - Minimum 10 labelled samples required
      - Training data never used as test performance
    """
    experiment_type = body.get("experiment_type", "")
    if not experiment_type:
        raise ValidationError("experiment_type is required")
    if experiment_type not in SUPPORTED_EXPERIMENT_TYPES:
        raise ValidationError(
            f"Unsupported experiment_type '{experiment_type}'. "
            f"Supported: {SUPPORTED_EXPERIMENT_TYPES}"
        )

    result = run_evaluation(
        db,
        experiment_type=experiment_type,
        dataset_ids=body.get("dataset_ids", []),
        model_name=body.get("model_name", ""),
        split_method=body.get("split_method", "random"),
        split_ratio=float(body.get("split_ratio", 0.2)),
        params=body.get("params"),
    )
    return create_response(result)


@router.get("/runs")
async def list_evaluation_runs(
    experiment_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """List all evaluation experiments with optional filtering."""
    q = db.query(Experiment)
    if experiment_type:
        q = q.filter(Experiment.experiment_type == experiment_type)
    if status:
        q = q.filter(Experiment.status == status)
    experiments = q.order_by(Experiment.created_at.desc()).limit(limit).all()

    return create_response([
        {
            "id": str(e.id),
            "experiment_type": e.experiment_type,
            "model_name": e.model_name,
            "status": e.status,
            "metrics": e.metrics,
            "split_method": e.split_method,
            "split_ratio": e.split_ratio,
            "created_at": e.created_at.isoformat() if e.created_at else None,
            "completed_at": e.completed_at.isoformat() if e.completed_at else None,
        }
        for e in experiments
    ])


@router.get("/runs/{evaluation_id}")
async def get_evaluation_run(evaluation_id: str, db: Session = Depends(get_db)):
    """Get full evaluation run detail including metrics and configuration."""
    exp_id = validate_id(evaluation_id, "evaluation_id")
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise NotFoundError(f"Evaluation run {evaluation_id} not found")
    return create_response({
        "id": str(exp.id),
        "experiment_type": exp.experiment_type,
        "model_name": exp.model_name,
        "status": exp.status,
        "config": exp.config,
        "metrics": exp.metrics,
        "train_history": exp.train_history,
        "split_method": exp.split_method,
        "split_ratio": exp.split_ratio,
        "error_message": exp.error_message,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "started_at": exp.started_at.isoformat() if exp.started_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    })


@router.get("/runs/{evaluation_id}/metrics")
async def get_evaluation_metrics(evaluation_id: str, db: Session = Depends(get_db)):
    """Get metrics for a specific evaluation run."""
    exp_id = validate_id(evaluation_id, "evaluation_id")
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise NotFoundError(f"Evaluation run {evaluation_id} not found")
    if exp.status != "completed":
        return create_response({
            "status": exp.status,
            "message": f"Evaluation is {exp.status}. Metrics available only after completion.",
        })
    return create_response({"metrics": exp.metrics, "experiment_id": evaluation_id})


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@router.post("/compare")
async def compare_endpoint(body: dict, db: Session = Depends(get_db)):
    """Compare multiple evaluation experiments side-by-side.

    Body: { experiment_ids: [uuid, ...] }

    Comparison is only valid between experiments with the same:
    - experiment_type
    - dataset
    - evaluation target
    Incompatible comparisons are flagged with warnings.
    """
    exp_ids = body.get("experiment_ids", [])
    if len(exp_ids) < 2:
        raise ValidationError("Provide at least 2 experiment_ids for comparison")
    result = compare_experiments(db, exp_ids)
    return create_response(result)


@router.get("/comparisons")
async def list_comparisons(ids: str = Query(default=""), db: Session = Depends(get_db)):
    """Compare experiments by IDs (comma-separated query param)."""
    if not ids:
        return create_response({
            "message": "Provide experiment IDs as ?ids=uuid1,uuid2 to compare"
        })
    experiment_ids = [i.strip() for i in ids.split(",") if i.strip()]
    result = compare_experiments(db, experiment_ids)
    return create_response(result)
