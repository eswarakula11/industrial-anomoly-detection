"""Root-cause ranking and confirmation endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.db.id_helpers import validate_id
from app.services.gnn_service import rank_root_causes

router = APIRouter()


@router.post("/rank")
async def rank_root_causes_endpoint(body: dict, db: Session = Depends(get_db)):
    """Rank root-cause candidates. Body: { analysis_id, model_name, top_k }"""
    analysis_id = body.get("analysis_id")
    if not analysis_id:
        return create_response({"error": "analysis_id required"})
    model_name = body.get("model_name", "exploratory")
    top_k = int(body.get("top_k", 10))
    result = rank_root_causes(db, analysis_id, model_name, top_k)
    return create_response(result)


@router.get("/{analysis_id}")
async def get_root_causes(analysis_id: str, db: Session = Depends(get_db)):
    """Get root-cause ranking results."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.analysis import RootCauseCandidate
    candidates = db.query(RootCauseCandidate).filter(
        RootCauseCandidate.analysis_id == aid
    ).order_by(RootCauseCandidate.rank).all()

    return create_response({
        "candidates": [
            {"id": str(c.id), "rank": c.rank, "score": c.score,
             "supervision_type": c.supervision_type,
             "verification_status": c.verification_status,
             "description": c.candidate_description,
             "machine_id": c.machine_id, "supporting_nodes": c.supporting_nodes,
             "evidence_paths": c.evidence_paths}
            for c in candidates
        ]
    })


@router.post("/{candidate_id}/confirm")
async def confirm_root_cause(candidate_id: str, body: dict, db: Session = Depends(get_db)):
    """Upgrade a hypothetical root cause to confirmed with user-provided evidence.

    Body: { confirmation_evidence (required, non-empty), confirmed_by (optional), linked_record_id (optional) }
    """
    c_id = validate_id(candidate_id, "candidate_id")
    evidence = (body.get("confirmation_evidence") or "").strip()
    if not evidence:
        raise ValidationError("confirmation_evidence must not be empty")

    from app.db.models.analysis import RootCauseCandidate, RootCauseConfirmation
    candidate = db.query(RootCauseCandidate).filter(RootCauseCandidate.id == c_id).first()
    if not candidate:
        raise NotFoundError(f"Candidate {candidate_id} not found")

    db.add(RootCauseConfirmation(
        candidate_id=candidate.id,
        confirmed_by=body.get("confirmed_by", "user"),
        confirmation_evidence=evidence,
        linked_record_id=body.get("linked_record_id"),
    ))
    candidate.verification_status = "confirmed"
    db.commit()

    return create_response({
        "candidate_id": candidate_id,
        "status": "confirmed",
        "message": "Root cause confirmed with user-provided evidence.",
    })
