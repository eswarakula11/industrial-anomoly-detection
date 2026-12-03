"""Report generation and download endpoints — Phase 12.

Generates PDF, CSV, JSON, and Excel reports from actual persisted data.
All reports include provenance (experiment IDs, model versions, generated timestamp).
"""

import os
from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.db.id_helpers import validate_id
from app.services.report_service import generate_report, list_reports
from app.db.models.output import Report

router = APIRouter()

SUPPORTED_FORMATS = ["pdf", "csv", "json", "xlsx"]
SUPPORTED_REPORT_TYPES = [
    "anomaly_summary",
    "experiment_summary",
    "root_cause",
    "evaluation",
    "full_pipeline",
]


@router.post("/generate")
async def generate_report_endpoint(body: dict, db: Session = Depends(get_db)):
    """Generate a report from actual persisted data.

    Body:
      report_type: anomaly_summary | experiment_summary | root_cause | evaluation | full_pipeline
      analysis_id: UUID of a ModelRun or analysis
      format: pdf | csv | json | xlsx  (default: pdf)
      include_experiments: list of Experiment UUIDs to include in the report

    Reports are generated from actual DB records only.
    Missing metrics are explicitly labelled "N/A" or "Not measured".
    """
    report_type = body.get("report_type", "anomaly_summary")
    analysis_id = body.get("analysis_id", "")
    fmt = body.get("format", "pdf").lower()
    include_experiments = body.get("include_experiments", [])

    if fmt not in SUPPORTED_FORMATS:
        raise ValidationError(f"Unsupported format '{fmt}'. Supported: {SUPPORTED_FORMATS}")

    # analysis_id is not strictly required — full_pipeline can aggregate everything
    if not analysis_id:
        analysis_id = "00000000-0000-0000-0000-000000000000"  # neutral placeholder

    result = generate_report(
        db,
        report_type=report_type,
        analysis_id=analysis_id,
        format=fmt,
        include_experiments=include_experiments or None,
    )
    return create_response(result)


@router.get("")
async def list_reports_endpoint(db: Session = Depends(get_db)):
    """List all generated reports with metadata and file availability."""
    return create_response(list_reports(db))


@router.get("/{report_id}")
async def get_report(report_id: str, db: Session = Depends(get_db)):
    """Get report metadata."""
    rpt_id = validate_id(report_id, "report_id")
    report = db.query(Report).filter(Report.id == rpt_id).first()
    if not report:
        raise NotFoundError("Report not found")
    return create_response({
        "id": str(report.id),
        "report_type": report.report_type,
        "format": report.format,
        "content_path": report.content_path,
        "file_exists": bool(report.content_path and os.path.exists(report.content_path)),
        "report_metadata": report.report_metadata,
        "created_at": report.created_at.isoformat() if report.created_at else None,
    })


@router.get("/{report_id}/download")
async def download_report(report_id: str, db: Session = Depends(get_db)):
    """Download a generated report file."""
    rpt_id = validate_id(report_id, "report_id")
    report = db.query(Report).filter(Report.id == rpt_id).first()
    if not report:
        raise NotFoundError("Report not found")
    if not report.content_path or not os.path.exists(report.content_path):
        raise NotFoundError("Report file not found on disk")

    media_types = {
        "pdf": "application/pdf",
        "csv": "text/csv",
        "json": "application/json",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "txt": "text/plain",
    }
    ext = os.path.splitext(report.content_path)[1].lstrip(".")
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(
        report.content_path,
        filename=os.path.basename(report.content_path),
        media_type=media_type,
    )
