"""Multimodal fusion endpoints — connects to multimodal service (Phase 7)."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response
from app.services.multimodal_service import run_multimodal_analysis

router = APIRouter()


@router.post("/analyze")
async def analyze_multimodal(body: dict, db: Session = Depends(get_db)):
    """Run multimodal matching and fusion.

    Body: { image_dataset_id, sensor_dataset_id, text_dataset_id, matching_strategy, timestamp_window_minutes, fusion_method }
    """
    result = run_multimodal_analysis(
        db,
        image_dataset_id=body.get("image_dataset_id"),
        sensor_dataset_id=body.get("sensor_dataset_id"),
        text_dataset_id=body.get("text_dataset_id"),
        matching_strategy=body.get("matching_strategy", "auto"),
        timestamp_window_minutes=body.get("timestamp_window_minutes", 30),
        fusion_method=body.get("fusion_method", "early"),
    )
    return create_response(result)


@router.get("/results/{analysis_id}")
async def get_multimodal_results(analysis_id: str):
    """Get multimodal results. (Stored as part of the analysis run)"""
    return create_response({"analysis_id": analysis_id, "message": "Use POST /api/multimodal/analyze to get matching report"})
