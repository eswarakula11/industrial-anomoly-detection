"""Dataset upload, inspection, and management endpoints."""

import hashlib
import os
import uuid

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import settings
from app.core.errors import FileUploadError, NotFoundError, create_response
from app.db.models.dataset import Dataset, DatasetColumn, DatasetFile, DatasetMapping
from app.services.dataset_inspection import inspect_file

router = APIRouter()

ALLOWED_EXTENSIONS = {
    "image": {"jpg", "jpeg", "png", "tiff", "bmp"},
    "data": {"csv", "xlsx", "json", "parquet"},
    "text": {"txt", "csv", "json", "xlsx", "docx", "pdf"},
    "document": {"pdf", "docx", "txt"},
}


def sanitize_filename(filename: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in filename)
    return f"{uuid.uuid4().hex[:8]}_{safe}"


def detect_file_type(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    for dtype, exts in ALLOWED_EXTENSIONS.items():
        if ext in exts:
            return dtype
    return "unknown"


def compute_checksum(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_id(dataset_id: str) -> str:
    """Validate UUID string format and return as string."""
    try:
        return str(uuid.UUID(dataset_id))
    except ValueError:
        raise NotFoundError("Invalid dataset ID format")


@router.post("/upload")
async def upload_dataset(
    files: list[UploadFile] = File(...),
    dataset_name: str = Form(...),
    dataset_type: str = Form("auto"),
    db: Session = Depends(get_db),
):
    """Upload files and auto-inspect dataset schema."""
    if dataset_type == "auto":
        dataset_type = detect_file_type(files[0].filename) if files else "unknown"

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    for f in files:
        if f.size and f.size > max_bytes:
            raise FileUploadError(f"File {f.filename} exceeds max size of {settings.MAX_UPLOAD_SIZE_MB}MB")
        # Security: reject unknown/unsupported file extensions
        detected_type = detect_file_type(f.filename or "")
        if detected_type == "unknown":
            ext = (f.filename or "").rsplit(".", 1)[-1].lower()
            raise FileUploadError(
                f"Unsupported file extension '.{ext}' for file '{f.filename}'. "
                "Supported: jpg, jpeg, png, tiff, bmp, csv, xlsx, json, txt, pdf, docx."
            )
        # Security: prevent path traversal in filenames
        if f.filename and (".." in f.filename or "/" in f.filename or "\\" in f.filename):
            raise FileUploadError(f"Invalid filename: '{f.filename}' contains path traversal characters.")

    dataset = Dataset(name=dataset_name, type=dataset_type, status="uploaded", n_files=len(files))
    db.add(dataset)
    db.flush()

    ds_id_str = str(dataset.id)
    upload_dir = os.path.join(settings.UPLOAD_DIR, ds_id_str)
    os.makedirs(upload_dir, exist_ok=True)

    saved_files = []
    for f in files:
        safe_name = sanitize_filename(f.filename)
        filepath = os.path.join(upload_dir, safe_name)
        content = await f.read()
        with open(filepath, "wb") as out:
            out.write(content)
        checksum = compute_checksum(filepath)
        file_type = detect_file_type(f.filename)

        db_file = DatasetFile(
            dataset_id=dataset.id,
            filename=safe_name,
            original_filename=f.filename,
            filepath=filepath,
            file_type=file_type,
            file_size=os.path.getsize(filepath),
            checksum=checksum,
        )
        db.add(db_file)
        saved_files.append({"original_filename": f.filename, "saved_as": safe_name, "file_type": file_type})

    db.commit()

    # Auto-inspect files and store column info
    total_records = 0
    for db_file in db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id_str).all():
        try:
            report = inspect_file(db_file.filepath, db_file.file_type)
        except Exception as e:
            report = {"error": str(e)}
        if report.get("n_records"):
            total_records += int(report["n_records"])
        if report.get("columns"):
            for col_info in report["columns"]:
                db_col = DatasetColumn(
                    dataset_id=dataset.id,
                    column_name=col_info["column_name"],
                    dtype=col_info["dtype"],
                    n_missing=col_info["n_missing"],
                    n_unique=col_info["n_unique"],
                    sample_values=col_info["sample_values"],
                    suggested_role=col_info["suggested_role"],
                )
                db.add(db_col)

    dataset.n_records = total_records
    db.commit()

    return create_response({
        "dataset_id": ds_id_str,
        "name": dataset.name,
        "type": dataset.type,
        "n_files": len(files),
        "n_records": total_records,
        "files": saved_files,
        "message": "Files uploaded and inspected. Review schema and confirm column mappings.",
    })


@router.get("")
async def list_datasets(db: Session = Depends(get_db)):
    """List all datasets."""
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return create_response([
        {
            "id": str(d.id),
            "name": d.name,
            "type": d.type,
            "status": d.status,
            "n_records": d.n_records,
            "n_files": d.n_files,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in datasets
    ])


@router.get("/workflow/current")
async def get_current_workflow_state(db: Session = Depends(get_db)):
    from app.services.workflow_service import get_current_workflow
    return create_response(get_current_workflow(db))


@router.get("/{dataset_id}")
async def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Get dataset detail with files, columns, and mappings."""
    ds_id = _validate_id(dataset_id)
    dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
    if not dataset:
        raise NotFoundError(f"Dataset {dataset_id} not found")

    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
    columns = db.query(DatasetColumn).filter(DatasetColumn.dataset_id == ds_id).all()
    mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()

    return create_response({
        "id": str(dataset.id),
        "name": dataset.name,
        "type": dataset.type,
        "status": dataset.status,
        "n_records": dataset.n_records,
        "n_files": dataset.n_files,
        "created_at": dataset.created_at.isoformat() if dataset.created_at else None,
        "files": [
            {"id": str(f.id), "filename": f.original_filename,
             "file_type": f.file_type, "file_size": f.file_size}
            for f in files
        ],
        "columns": [
            {"id": str(c.id), "column_name": c.column_name, "dtype": c.dtype,
             "n_missing": c.n_missing, "n_unique": c.n_unique,
             "sample_values": c.sample_values, "suggested_role": c.suggested_role}
            for c in columns
        ],
        "mappings": [
            {"id": str(m.id), "role": m.role, "column_name": m.column_name, "is_custom": m.is_custom}
            for m in mappings
        ],
    })


@router.get("/{dataset_id}/preview")
async def preview_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Return a live CSV preview and inferred feature types for the selected dataset."""
    from app.services.tabular_anomaly_service import inspect_uploaded_frame, load_uploaded_frame

    ds_id = _validate_id(dataset_id)
    try:
        frame, filenames = load_uploaded_frame(db, ds_id)
        preview = inspect_uploaded_frame(frame)
    except ValueError as exc:
        raise FileUploadError(str(exc)) from exc
    preview["dataset_id"] = ds_id
    preview["source_files"] = filenames
    return create_response(preview)


@router.post("/{dataset_id}/anomaly-detection")
async def detect_dataset_anomalies(
    dataset_id: str,
    body: dict,
    db: Session = Depends(get_db),
):
    """Run configurable sensor-statistical and graph-neighbor analysis on uploaded CSV rows."""
    from app.services.tabular_anomaly_service import (
        cache_dataset_detection,
        detect_dataset_anomalies,
        load_uploaded_frame,
        normalize_detection_options,
    )

    ds_id = _validate_id(dataset_id)
    try:
        submitted_options = body.get("options", body)
        if "threshold" in submitted_options and "score_threshold" not in submitted_options:
            submitted_options = {
                **submitted_options,
                "score_threshold": submitted_options["threshold"],
            }
        options = normalize_detection_options(submitted_options)
        frame, filenames = load_uploaded_frame(db, ds_id)
        result = detect_dataset_anomalies(frame, options=options)
    except (ValueError, TypeError) as exc:
        raise FileUploadError(str(exc)) from exc
    cache_dataset_detection(db, ds_id, options, result, filenames)
    result["dataset_id"] = ds_id
    result["source_files"] = filenames
    return create_response(result)


@router.post("/{dataset_id}/inspect")
async def inspect_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Re-run schema inspection on an existing dataset."""
    ds_id = _validate_id(dataset_id)
    dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
    if not dataset:
        raise NotFoundError(f"Dataset {dataset_id} not found")

    db.query(DatasetColumn).filter(DatasetColumn.dataset_id == ds_id).delete()
    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
    total_records = 0
    reports = []

    for db_file in files:
        try:
            report = inspect_file(db_file.filepath, db_file.file_type)
        except Exception as e:
            report = {"error": str(e)}
        reports.append({"filename": db_file.original_filename, "report": report})
        if report.get("n_records"):
            total_records += int(report["n_records"])
        if report.get("columns"):
            for col_info in report["columns"]:
                db.add(DatasetColumn(
                    dataset_id=dataset.id,
                    column_name=col_info["column_name"],
                    dtype=col_info["dtype"],
                    n_missing=col_info["n_missing"],
                    n_unique=col_info["n_unique"],
                    sample_values=col_info["sample_values"],
                    suggested_role=col_info["suggested_role"],
                ))

    dataset.n_records = total_records
    db.commit()
    return create_response({"dataset_id": dataset_id, "n_records": total_records, "reports": reports})


@router.put("/{dataset_id}/mappings")
async def save_mappings(dataset_id: str, mappings: dict, db: Session = Depends(get_db)):
    """Save user-confirmed column mappings."""
    ds_id = _validate_id(dataset_id)
    dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
    if not dataset:
        raise NotFoundError(f"Dataset {dataset_id} not found")

    db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).delete()

    for role, column_name in mappings.items():
        if column_name and column_name != "none":
            cols = column_name if isinstance(column_name, list) else [column_name]
            for col in cols:
                db.add(DatasetMapping(dataset_id=dataset.id, role=role, column_name=col, is_custom=False))

    dataset.status = "mapped"
    db.commit()
    return create_response({"dataset_id": dataset_id, "status": "mapped", "message": "Mappings saved."})


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Delete dataset and associated files."""
    ds_id = _validate_id(dataset_id)
    dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
    if not dataset:
        raise NotFoundError(f"Dataset {dataset_id} not found")

    upload_dir = os.path.join(settings.UPLOAD_DIR, ds_id)
    if os.path.exists(upload_dir):
        import shutil
        shutil.rmtree(upload_dir)

    db.delete(dataset)
    db.commit()
    return create_response({"dataset_id": dataset_id, "message": "Dataset deleted."})
