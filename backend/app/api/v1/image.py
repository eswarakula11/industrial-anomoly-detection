"""Image anomaly detection endpoints.

Phase 4: Full image anomaly detection pipeline with:
- Dataset compatibility checking
- Model selection and configuration
- Training (supervised, with group-aware splits)
- Inference (unsupervised PatchCore + supervised CNN)
- Prediction history and detail
- Explainability (Grad-CAM, anomaly maps)
- Experiment tracking
"""

import os
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError
from app.db.id_helpers import validate_id
from app.services.image_service import (
    run_image_analysis,
    generate_gradcam,
    get_available_models,
    get_image_compatible_datasets,
    train_image_model,
    get_image_experiments,
    get_experiment_detail,
    get_prediction_detail,
    explain_prediction,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Dataset and model selection
# ---------------------------------------------------------------------------

@router.get("/datasets")
async def list_image_datasets(db: Session = Depends(get_db)):
    """List datasets that contain image files or have an image_path column mapped."""
    return create_response(get_image_compatible_datasets(db))


@router.get("/models")
async def list_models():
    """List available image model architectures with their capabilities."""
    return create_response(get_available_models())


@router.post("/configure")
async def configure_model(body: dict):
    """Save a model configuration (stored in experiment config when training starts).

    Body: { model_name, epochs, learning_rate, batch_size, target_size, split_method, test_ratio }
    """
    config = {
        "model_name": body.get("model_name", "patchcore"),
        "epochs": int(body.get("epochs", 10)),
        "learning_rate": float(body.get("learning_rate", 1e-3)),
        "batch_size": int(body.get("batch_size", 16)),
        "target_size": body.get("target_size", [224, 224]),
        "split_method": body.get("split_method", "random"),
        "test_ratio": float(body.get("test_ratio", 0.2)),
        "val_ratio": float(body.get("val_ratio", 0.15)),
    }
    return create_response({"configuration": config, "message": "Configuration saved. Use with /train or /analyze."})


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@router.post("/train")
async def train_model(body: dict, db: Session = Depends(get_db)):
    """Train a supervised image classification model.

    Body: { dataset_id, model_name, params: { epochs, learning_rate, batch_size, split_method, ... } }

    Requires labeled images (defect_label or anomaly_label column mapped).
    Implements group-aware data splitting to prevent leakage.
    """
    dataset_id = body.get("dataset_id")
    if not dataset_id:
        raise NotFoundError("dataset_id is required")
    model_name = body.get("model_name", "resnet18")
    params = body.get("params", {})
    result = train_image_model(db, dataset_id, model_name, params)
    return create_response(result)


@router.get("/train/{experiment_id}/status")
async def get_training_status(experiment_id: str, db: Session = Depends(get_db)):
    """Get the status of a training run."""
    return create_response(get_experiment_detail(db, experiment_id))


@router.get("/experiments")
async def list_experiments(db: Session = Depends(get_db)):
    """List all image experiments (training + inference runs)."""
    return create_response(get_image_experiments(db))


@router.get("/experiments/{experiment_id}")
async def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    """Get detailed information about a specific experiment."""
    return create_response(get_experiment_detail(db, experiment_id))


# ---------------------------------------------------------------------------
# Inference / analysis
# ---------------------------------------------------------------------------

@router.post("/analyze")
async def analyze_image(body: dict, db: Session = Depends(get_db)):
    """Run image anomaly detection (inference).

    Body: { dataset_id, model_name, params: { target_size, batch_size, anomaly_threshold } }

    For unsupervised models (patchcore, autoencoder): fits on the data, then scores all images.
    For supervised models: requires a trained model checkpoint from /train.
    """
    dataset_id = body.get("dataset_id")
    if not dataset_id:
        raise NotFoundError("dataset_id is required")
    model_name = body.get("model_name", "patchcore")
    params = body.get("params", {})
    result = run_image_analysis(db, dataset_id, model_name, params)
    return create_response(result)


@router.get("/results")
async def list_results(
    analysis_id: str = None,
    page: int = 1,
    page_size: int = 20,
    filter_pred: str = None,
    db: Session = Depends(get_db),
):
    """List image analysis results, optionally filtered by analysis_id and prediction."""
    from app.db.models.analysis import Anomaly

    q = db.query(Anomaly).filter(Anomaly.source_type == "image")
    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q = q.filter(Anomaly.analysis_id == aid)
    if filter_pred:
        q = q.filter(Anomaly.prediction == filter_pred)

    total = q.count()
    results = q.order_by(Anomaly.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()

    return create_response({
        "total": total,
        "page": page,
        "page_size": page_size,
        "results": [
            {
                "id": str(r.id),
                "source_record_id": r.source_record_id,
                "analysis_id": str(r.analysis_id) if r.analysis_id else None,
                "prediction": r.prediction,
                "anomaly_score": r.anomaly_score,
                "model_name": r.model_name,
                "machine_id": r.machine_id,
                "localization_url": f"/uploads/results/{str(r.analysis_id)}/{os.path.basename(r.localization_path)}" if r.localization_path else None,
                "gradcam_url": f"/uploads/gradcam/{os.path.basename(r.gradcam_path)}" if r.gradcam_path else None,
                "verification_status": r.verification_status,
                "source_file": r.source_file,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in results
        ],
    })


@router.get("/results/{analysis_id}")
async def get_image_results(analysis_id: str, page: int = 1, page_size: int = 20,
                             filter_pred: str = None, db: Session = Depends(get_db)):
    """Get paginated image analysis results for a specific analysis run."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.analysis import Anomaly
    q = db.query(Anomaly).filter(Anomaly.analysis_id == aid, Anomaly.source_type == "image")
    if filter_pred:
        q = q.filter(Anomaly.prediction == filter_pred)
    total = q.count()
    results = q.order_by(Anomaly.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "results": [
            {
                "id": str(r.id),
                "source_record_id": r.source_record_id,
                "analysis_id": str(r.analysis_id) if r.analysis_id else None,
                "prediction": r.prediction,
                "anomaly_score": r.anomaly_score,
                "model_name": r.model_name,
                "machine_id": r.machine_id,
                "localization_url": f"/uploads/results/{analysis_id}/{os.path.basename(r.localization_path)}" if r.localization_path else None,
                "gradcam_url": f"/uploads/gradcam/{os.path.basename(r.gradcam_path)}" if r.gradcam_path else None,
                "verification_status": r.verification_status,
                "source_file": r.source_file,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in results
        ],
    })


@router.get("/prediction/{prediction_id}")
async def get_prediction(prediction_id: str, db: Session = Depends(get_db)):
    """Get full detail for a single image prediction."""
    return create_response(get_prediction_detail(db, prediction_id))


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------

@router.post("/explain/{prediction_id}")
async def explain_image_prediction(prediction_id: str, db: Session = Depends(get_db)):
    """Generate or retrieve explanation for a specific prediction.

    - PatchCore: returns the spatial anomaly map (already computed during inference).
    - CNN classifiers (ResNet, EfficientNet): generates Grad-CAM heatmap.
    - Incompatible models: returns a clear message explaining why explanation is unavailable.
    """
    return create_response(explain_prediction(db, prediction_id))


@router.post("/explain")
async def explain_image(body: dict, db: Session = Depends(get_db)):
    """Generate Grad-CAM explanation for an image (legacy endpoint).

    Body: { model_path, image_path, target_class }
    """
    model_path = body.get("model_path", "")
    image_path = body.get("image_path", "")
    target_class = body.get("target_class")
    if not model_path or not image_path:
        raise NotFoundError("model_path and image_path are required")
    overlay_path = generate_gradcam(db, model_path, image_path, target_class)
    return create_response({"gradcam_url": f"/uploads/gradcam/{os.path.basename(overlay_path)}"})
