"""Multimodal fusion API endpoints (Phase 7).

All endpoints under /api/fusion/

Scientific integrity: Every response makes explicit what was matched, what
was not matched, what is ambiguous, and what is missing. No endpoint returns
a "confirmed root cause". No endpoint treats timestamp proximity as proof
of identity.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError
from app.db.id_helpers import validate_id
from app.services.fusion_service import (
    get_available_evidence,
    save_entity_mappings,
    get_entity_mappings,
    run_matching,
    get_matching_report,
    run_fusion,
    get_fusion_runs,
    get_fusion_run_detail,
    get_fusion_result_evidence,
    FUSION_STRATEGIES,
    MATCHING_STRATEGIES,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Evidence discovery
# ---------------------------------------------------------------------------

@router.get("/available-evidence")
async def available_evidence(db: Session = Depends(get_db)):
    """Summarise available image, sensor, and text evidence across all modalities.

    Returns record counts, identifier availability, and compatible matching strategies.
    Use this to understand what can be matched before configuring a matching run.
    """
    return create_response(get_available_evidence(db))


# ---------------------------------------------------------------------------
# Entity mappings (user-defined identifier translations)
# ---------------------------------------------------------------------------

@router.post("/mappings")
async def create_mappings(body: dict, db: Session = Depends(get_db)):
    """Save user-defined identifier mappings between datasets.

    Body: { mappings: [ { name, source_dataset_id, source_id_field, source_id_value,
                           target_dataset_id, target_id_field, target_id_value } ] }

    Example: map machine_id="PUMP-01" in sensor dataset to machine_id="P001" in image dataset.
    """
    mappings = body.get("mappings", [])
    if not mappings:
        raise NotFoundError("At least one mapping is required in 'mappings' list")
    result = save_entity_mappings(db, mappings)
    return create_response(result)


@router.get("/mappings")
async def list_mappings(db: Session = Depends(get_db)):
    """List all saved entity mappings."""
    return create_response(get_entity_mappings(db))


# ---------------------------------------------------------------------------
# Matching strategies
# ---------------------------------------------------------------------------

@router.get("/strategies")
async def list_strategies():
    """List available matching and fusion strategies."""
    return create_response({
        "matching_strategies": [
            {"name": k, "description": v} for k, v in MATCHING_STRATEGIES.items()
        ],
        "fusion_strategies": [
            {"name": k, **v} for k, v in FUSION_STRATEGIES.items()
        ],
    })


# ---------------------------------------------------------------------------
# Matching runs
# ---------------------------------------------------------------------------

@router.post("/match")
async def match_records(body: dict, db: Session = Depends(get_db)):
    """Run the record-matching pipeline across modalities.

    Body: {
        image_dataset_id, sensor_dataset_id, text_dataset_id,
        image_analysis_id, sensor_analysis_id, text_analysis_id,  # optional — filter by specific run
        matching_strategy,  # auto | exact_id | machine_timestamp | explicit
        timestamp_window_minutes  # default 30
    }

    Returns a matching_run_id. Use GET /match/{id}/report for the full report.

    Rules enforced:
    - Never matches by row order.
    - Never treats filename as identity.
    - Timestamp proximity is flagged as ambiguous, not confirmed.
    - Conflicting identifiers are reported, not silently resolved.
    """
    result = run_matching(
        db,
        image_dataset_id=body.get("image_dataset_id"),
        sensor_dataset_id=body.get("sensor_dataset_id"),
        text_dataset_id=body.get("text_dataset_id"),
        image_analysis_id=body.get("image_analysis_id"),
        sensor_analysis_id=body.get("sensor_analysis_id"),
        text_analysis_id=body.get("text_analysis_id"),
        matching_strategy=body.get("matching_strategy", "auto"),
        timestamp_window_minutes=int(body.get("timestamp_window_minutes", 30)),
    )
    return create_response(result)


@router.get("/match/{match_run_id}")
async def get_match_run(match_run_id: str, db: Session = Depends(get_db)):
    """Get summary status for a matching run."""
    mrun_id = validate_id(match_run_id, "match_run_id")
    from app.db.models.fusion import MatchingRun
    mrun = db.query(MatchingRun).filter(MatchingRun.id == mrun_id).first()
    if not mrun:
        raise NotFoundError("Matching run not found")
    return create_response({
        "id": str(mrun.id), "strategy": mrun.matching_strategy,
        "status": mrun.status,
        "total_matched_groups": mrun.total_matched_groups,
        "total_unmatched": {
            "image": mrun.total_unmatched_image,
            "sensor": mrun.total_unmatched_sensor,
            "text": mrun.total_unmatched_text,
        },
        "total_ambiguous": mrun.total_ambiguous,
        "data_quality_warnings": mrun.data_quality_warnings or [],
        "created_at": mrun.created_at.isoformat() if mrun.created_at else None,
    })


@router.get("/match/{match_run_id}/report")
async def get_match_report(match_run_id: str, db: Session = Depends(get_db)):
    """Get the full matching report including matched groups and unmatched records.

    Every matched group shows:
    - Which modalities are present
    - Which are missing
    - The matching method used
    - Whether the association is ambiguous
    - Any identifier conflicts
    - The evidence string describing why the records were grouped
    """
    return create_response(get_matching_report(db, match_run_id))


# ---------------------------------------------------------------------------
# Fusion configuration and runs
# ---------------------------------------------------------------------------

@router.post("/configure")
async def configure_fusion(body: dict):
    """Return a validated fusion configuration. Does not start a run.

    Body: { fusion_strategy, matching_run_id, config: {...} }
    """
    strategy = body.get("fusion_strategy", "evidence_level")
    if strategy not in FUSION_STRATEGIES:
        raise NotFoundError(f"Unknown fusion strategy. Available: {list(FUSION_STRATEGIES.keys())}")
    info = FUSION_STRATEGIES[strategy]
    return create_response({
        "fusion_strategy": strategy,
        "strategy_info": info,
        "config": body.get("config", {}),
        "message": f"Configuration validated. Use POST /api/fusion/run to execute.",
    })


@router.post("/run")
async def run_fusion_endpoint(body: dict, db: Session = Depends(get_db)):
    """Execute a fusion strategy on a completed matching run.

    Body: { matching_run_id, fusion_strategy, config }

    Available strategies:
    - evidence_level: aggregates observations — always available
    - late_decision: combines existing model outputs
    - early_feature: concatenates feature vectors (requires compatible representations)

    None of these strategies train a new model. Combined assessments are
    descriptive strings, NOT probabilities or confirmed failure predictions.
    """
    matching_run_id = body.get("matching_run_id")
    if not matching_run_id:
        raise NotFoundError("matching_run_id is required")
    result = run_fusion(
        db,
        matching_run_id=matching_run_id,
        fusion_strategy=body.get("fusion_strategy", "evidence_level"),
        config=body.get("config", {}),
    )
    return create_response(result)


@router.get("/runs")
async def list_fusion_runs(db: Session = Depends(get_db)):
    """List all fusion runs."""
    return create_response(get_fusion_runs(db))


@router.get("/runs/{fusion_run_id}")
async def get_fusion_run(fusion_run_id: str, db: Session = Depends(get_db)):
    """Get detailed results for a fusion run, including per-group assessments."""
    return create_response(get_fusion_run_detail(db, fusion_run_id))


@router.get("/runs/{fusion_run_id}/evidence")
async def get_evidence(fusion_run_id: str, db: Session = Depends(get_db)):
    """Get full evidence details for all results in a fusion run.

    Each entry links back to the original image prediction, sensor prediction,
    and text extraction — preserving complete provenance.
    """
    return create_response(get_fusion_result_evidence(db, fusion_run_id))
