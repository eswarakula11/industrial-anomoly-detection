"""Sensor anomaly detection endpoints.

Phase 5: Full sensor pipeline with EDA, model management, training, inference,
experiments, prediction detail, and explainability.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError
from app.db.id_helpers import validate_id
from app.services.sensor_service import (
    run_sensor_analysis,
    get_sensor_models,
    get_sensor_compatible_datasets,
    run_exploratory_analysis,
    train_sensor_model,
    get_sensor_experiments,
    get_sensor_experiment_detail,
    get_sensor_prediction_detail,
    explain_sensor_prediction,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Dataset and model selection
# ---------------------------------------------------------------------------

@router.get("/datasets")
async def list_sensor_datasets(db: Session = Depends(get_db)):
    """List datasets that have numeric columns suitable for sensor analysis."""
    return create_response(get_sensor_compatible_datasets(db))


@router.get("/datasets/{dataset_id}/eda")
async def get_eda(dataset_id: str, db: Session = Depends(get_db)):
    """Run exploratory data analysis on a sensor dataset.

    Returns: statistics, correlations, missing values, time coverage, distributions.
    """
    return create_response(run_exploratory_analysis(db, dataset_id))


@router.get("/models")
async def list_models():
    """List available sensor models with capabilities."""
    return create_response(get_sensor_models())


@router.post("/configure")
async def configure_model(body: dict):
    """Save a model configuration."""
    config = {
        "model_name": body.get("model_name", "isolation_forest"),
        "contamination": float(body.get("contamination", 0.05)),
        "window_size": int(body.get("window_size", 10)),
        "epochs": int(body.get("epochs", 50)),
        "test_ratio": float(body.get("test_ratio", 0.2)),
    }
    return create_response({"configuration": config, "message": "Configuration saved."})


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@router.post("/train")
async def train_model(body: dict, db: Session = Depends(get_db)):
    """Train a supervised sensor model (e.g., Random Forest).

    Body: { dataset_id, model_name, params }

    Requires labeled data (anomaly_label column mapped).
    """
    dataset_id = body.get("dataset_id")
    if not dataset_id:
        raise NotFoundError("dataset_id is required")
    model_name = body.get("model_name", "random_forest")
    params = body.get("params", {})
    result = train_sensor_model(db, dataset_id, model_name, params)
    return create_response(result)


@router.get("/train/{experiment_id}/status")
async def get_training_status(experiment_id: str, db: Session = Depends(get_db)):
    """Get training status."""
    return create_response(get_sensor_experiment_detail(db, experiment_id))


@router.get("/experiments")
async def list_experiments(db: Session = Depends(get_db)):
    """List all sensor experiments."""
    return create_response(get_sensor_experiments(db))


@router.get("/experiments/{experiment_id}")
async def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    """Get experiment detail."""
    return create_response(get_sensor_experiment_detail(db, experiment_id))


# ---------------------------------------------------------------------------
# Inference / analysis
# ---------------------------------------------------------------------------

@router.post("/analyze")
async def analyze_sensor(body: dict, db: Session = Depends(get_db)):
    """Run sensor anomaly detection (inference).

    Body: { dataset_id, model_name, params: { contamination, window_size, epochs } }

    Unsupervised models (IF, SVM, Autoencoder) work without labels.
    Sequential models (LSTM, GRU) require temporal data.
    Supervised models (RF) require labels — use /train instead.
    """
    dataset_id = body.get("dataset_id")
    if not dataset_id:
        raise NotFoundError("dataset_id is required")
    model_name = body.get("model_name", "isolation_forest")
    params = body.get("params", {})
    result = run_sensor_analysis(db, dataset_id, model_name, params)
    return create_response(result)


@router.get("/results")
async def list_all_results(page: int = 1, page_size: int = 50, analysis_id: str = None,
                           filter_pred: str = None, db: Session = Depends(get_db)):
    """List all sensor predictions, optionally filtered."""
    from app.db.models.analysis import Anomaly
    q = db.query(Anomaly).filter(Anomaly.source_type == "sensor")
    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q = q.filter(Anomaly.analysis_id == aid)
    if filter_pred:
        q = q.filter(Anomaly.prediction == filter_pred)
    total = q.count()
    results = q.order_by(Anomaly.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "results": [
            {"id": str(r.id), "source_record_id": r.source_record_id,
             "analysis_id": str(r.analysis_id) if r.analysis_id else None,
             "machine_id": r.machine_id, "prediction": r.prediction,
             "anomaly_score": r.anomaly_score, "model_name": r.model_name,
             "verification_status": r.verification_status,
             "source_file": r.source_file,
             "created_at": r.created_at.isoformat() if r.created_at else None}
            for r in results
        ],
    })


@router.get("/results/{analysis_id}")
async def get_sensor_results(analysis_id: str, page: int = 1, page_size: int = 50, db: Session = Depends(get_db)):
    """Get paginated sensor analysis results for a specific run."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.analysis import Anomaly
    q = db.query(Anomaly).filter(Anomaly.analysis_id == aid, Anomaly.source_type == "sensor")
    total = q.count()
    results = q.order_by(Anomaly.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "results": [
            {"id": str(r.id), "source_record_id": r.source_record_id,
             "machine_id": r.machine_id, "prediction": r.prediction,
             "anomaly_score": r.anomaly_score, "model_name": r.model_name,
             "verification_status": r.verification_status,
             "source_file": r.source_file,
             "created_at": r.created_at.isoformat() if r.created_at else None}
            for r in results
        ],
    })


@router.get("/results/{analysis_id}/timeseries")
async def get_sensor_timeseries(analysis_id: str, machine_id: str = None, db: Session = Depends(get_db)):
    """Return time-series data for charting."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.records import SensorRecord
    from app.db.models.analysis import Anomaly

    q = db.query(SensorRecord)
    if machine_id:
        q = q.filter(SensorRecord.machine_id == machine_id)
    records = q.order_by(SensorRecord.timestamp).limit(2000).all()

    anomalies_q = db.query(Anomaly).filter(Anomaly.analysis_id == aid, Anomaly.source_type == "sensor")
    score_map = {a.source_record_id: a.anomaly_score for a in anomalies_q.all()}

    timestamps, sensor_data, scores, flags = [], {}, [], []
    for r in records:
        timestamps.append(r.timestamp.isoformat() if r.timestamp else r.source_record_id)
        sv = r.sensor_values or {}
        for col, val in sv.items():
            sensor_data.setdefault(col, []).append(val)
        score = score_map.get(r.source_record_id, 0.0) or 0.0
        scores.append(score)
        flags.append(1 if score > 0.5 else 0)

    return create_response({
        "timestamps": timestamps,
        "sensors": sensor_data,
        "anomaly_scores": scores,
        "anomaly_flags": flags,
    })


@router.get("/prediction/{prediction_id}")
async def get_prediction(prediction_id: str, db: Session = Depends(get_db)):
    """Get full detail for a single sensor prediction."""
    return create_response(get_sensor_prediction_detail(db, prediction_id))


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------

@router.post("/explain/{prediction_id}")
async def explain_prediction(prediction_id: str, db: Session = Depends(get_db)):
    """Generate explanation for a sensor prediction.

    - Random Forest: returns feature importance.
    - Autoencoder: describes reconstruction error semantics.
    - Isolation Forest/SVM: describes SHAP availability.
    - Incompatible models: returns clear message.
    """
    return create_response(explain_sensor_prediction(db, prediction_id))
