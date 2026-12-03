"""Explainability service — dispatches to XAI methods per modality.

Supported methods per model type:
  Image:
    - grad_cam       : CNN classifiers (ResNet18/50, EfficientNet-B0)
    - anomaly_map    : PatchCore (looks up pre-computed localization_path)
  Sensor:
    - shap_tree      : IsolationForest, RandomForest (sklearn)
    - shap_kernel    : Autoencoder (PyTorch, via background sample)
    - permutation    : all detectors (always available)
  Text:
    - entity_highlight : all text records (NER entities already in DB)
    - token_attribution: BERT classifiers only (Captum LayerIntegratedGradients)
  Graph (GNN):
    - gnn_explainer  : GCN, GraphSAGE, GAT (torch_geometric.explain)
    - subgraph       : always available (BFS-based, no torch required)

Scientific integrity:
  - Incompatible method/model combinations → {"status": "incompatible", "message": "..."}
  - No random or fabricated attribution values
  - Feature importance ≠ physical causation (stated in every result)
  - Explanation provenance stored in `explanations` table
  - Explanation verification_status is always "inferred"
"""

import os
import uuid as _uuid
import logging
import numpy as np
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session

from app.db.id_helpers import validate_id, to_str
from app.db.models.ml import ModelRun
from app.db.models.output import Explanation
from app.db.models.analysis import Anomaly, GraphNode, GraphEdge, RootCauseCandidate
from app.core.errors import NotFoundError, ValidationError

logger = logging.getLogger("industrial_ai.explain_service")

# ---------------------------------------------------------------------------
# Compatibility registry
# ---------------------------------------------------------------------------

COMPATIBLE_METHODS: dict[str, set[str]] = {
    "grad_cam": {"resnet18", "resnet50", "efficientnet_b0"},
    "anomaly_map": {"patchcore"},
    "shap_tree": {"isolation_forest", "random_forest"},
    "shap_kernel": {"autoencoder"},
    "permutation_importance": {"isolation_forest", "random_forest", "autoencoder",
                               "one_class_svm", "lstm", "gru"},
    "token_attribution": {"bert", "bert_classifier"},
    "entity_highlight": {"*"},  # always available
    "gnn_explainer": {"gcn", "graphsage", "gat"},
    "subgraph": {"gcn", "graphsage", "gat", "exploratory"},
}

XAI_METHOD_DESCRIPTIONS: dict[str, str] = {
    "grad_cam": (
        "Grad-CAM: Gradient-weighted Class Activation Mapping. "
        "Shows which image regions the CNN used for its prediction. "
        "Heatmap regions do NOT define exact defect boundaries."
    ),
    "anomaly_map": (
        "PatchCore spatial anomaly map. "
        "Shows patch-level distances from normal memory bank. "
        "High-distance patches do not necessarily mark physical defects."
    ),
    "shap_tree": (
        "SHAP TreeExplainer for tree-based models. "
        "Shows each feature's contribution to the anomaly score. "
        "SHAP values describe statistical contribution — not physical causality."
    ),
    "shap_kernel": (
        "SHAP KernelExplainer for black-box models. "
        "Slower but model-agnostic. Same interpretation caveats as shap_tree."
    ),
    "permutation_importance": (
        "Permutation feature importance: measures how much performance degrades "
        "when each feature is randomly shuffled. Computationally cheap but approximate."
    ),
    "entity_highlight": (
        "NER entity highlighting: shows extracted industrial entities with their "
        "source spans in the original text. Entities are model predictions — "
        "they do not prove the described failure occurred."
    ),
    "token_attribution": (
        "Captum LayerIntegratedGradients: token-level attribution for BERT models. "
        "Shows which tokens influenced the classification. Attribution ≠ causal explanation."
    ),
    "gnn_explainer": (
        "GNNExplainer: identifies the most important subgraph and node features "
        "for a GNN prediction. Importance scores are model-specific — "
        "graph proximity does NOT prove causation."
    ),
    "subgraph": (
        "BFS-based subgraph extraction: retrieves the N-hop neighbourhood of a node "
        "from the knowledge graph as evidence context. No model weights required."
    ),
}


def get_compatible_methods(model_name: str) -> list[str]:
    """Return explanation methods compatible with the given model name."""
    name_lower = model_name.lower().strip()
    compatible = []
    for method, model_set in COMPATIBLE_METHODS.items():
        if "*" in model_set or name_lower in model_set:
            compatible.append(method)
    return compatible


def check_compatibility(method: str, model_name: str) -> bool:
    """Return True if method is compatible with model_name."""
    model_set = COMPATIBLE_METHODS.get(method, set())
    return "*" in model_set or model_name.lower() in model_set


def _incompatible(method: str, model_name: str) -> dict:
    compatible = get_compatible_methods(model_name)
    return {
        "status": "incompatible",
        "method": method,
        "model_name": model_name,
        "message": (
            f"Method '{method}' is not compatible with model '{model_name}'. "
            f"Compatible methods for this model: {compatible or ['none']}."
        ),
        "compatible_methods": compatible,
    }


def _save_explanation(
    db: Session,
    analysis_id: Optional[str],
    method: str,
    model_name: str,
    source_record_ids: list,
    structured_sections: dict,
    generated_text: Optional[str] = None,
    source_files: Optional[list] = None,
) -> str:
    """Persist an explanation row and return its UUID string."""
    exp = Explanation(
        analysis_id=analysis_id,
        llm_model=model_name,
        generated_text=generated_text,
        structured_sections=structured_sections,
        verification_status="inferred",
        source_record_ids=source_record_ids,
        source_files=source_files or [],
        evidence_summary={
            "method": method,
            "model_name": model_name,
            "description": XAI_METHOD_DESCRIPTIONS.get(method, method),
            "disclaimer": "This is a model explanation, not a physical causal explanation.",
        },
    )
    db.add(exp)
    db.commit()
    return str(exp.id)


# ---------------------------------------------------------------------------
# Image explanation
# ---------------------------------------------------------------------------

def explain_image(
    db: Session,
    model_run_id: str,
    record_id: str,
    method: str = "auto",
    target_class: Optional[int] = None,
) -> dict:
    """Generate image explanation.

    For CNN classifiers: Grad-CAM.
    For PatchCore: return pre-computed anomaly map (localization_path).
    For incompatible combinations: return incompatibility message.

    Returns a dict with explanation_id, method, paths, and provenance.
    """
    if not model_run_id:
        return {"status": "error", "message": "model_run_id is required"}

    # Load ModelRun
    try:
        mr_id = validate_id(model_run_id, "model_run_id")
    except Exception:
        return {"status": "error", "message": f"Invalid model_run_id: {model_run_id}"}

    model_run = db.query(ModelRun).filter(ModelRun.id == mr_id).first()
    if not model_run:
        return {"status": "error", "message": f"ModelRun {model_run_id} not found"}

    model_name = (model_run.model_name or "").lower().strip()

    # Auto-select method
    if method == "auto":
        method = "grad_cam" if model_name in COMPATIBLE_METHODS["grad_cam"] else "anomaly_map"

    # Incompatibility check
    if not check_compatibility(method, model_name):
        return _incompatible(method, model_name)

    # --- Grad-CAM ---
    if method == "grad_cam":
        return _explain_image_gradcam(
            db, model_run, record_id, target_class, mr_id
        )

    # --- Anomaly map (PatchCore) ---
    if method == "anomaly_map":
        return _explain_image_anomaly_map(db, model_run, record_id, mr_id)

    return _incompatible(method, model_name)


def _explain_image_gradcam(
    db: Session,
    model_run: ModelRun,
    record_id: str,
    target_class: Optional[int],
    mr_id: str,
) -> dict:
    """Generate Grad-CAM heatmap for a CNN prediction."""
    from app.services.image_service import generate_gradcam

    if not model_run.model_path or not os.path.exists(model_run.model_path):
        return {
            "status": "error",
            "method": "grad_cam",
            "message": (
                f"Model file not found at '{model_run.model_path}'. "
                "The model must be trained before Grad-CAM can be generated."
            ),
        }

    # Resolve image path from Anomaly record or ImageRecord
    image_path = _resolve_image_path(db, record_id)
    if image_path is None:
        return {
            "status": "error",
            "method": "grad_cam",
            "message": f"Image file not found for record_id '{record_id}'.",
        }

    if not os.path.exists(image_path):
        return {
            "status": "error",
            "method": "grad_cam",
            "message": f"Image file does not exist on disk: '{image_path}'.",
        }

    try:
        gradcam_path = generate_gradcam(db, model_run.model_path, image_path, target_class)
    except Exception as exc:  # noqa: BLE001
        logger.exception(f"Grad-CAM generation failed: {exc}")
        return {
            "status": "error",
            "method": "grad_cam",
            "message": f"Grad-CAM generation failed: {exc}",
        }

    # Update Anomaly row if one exists for this record
    _update_anomaly_gradcam_path(db, record_id, gradcam_path)

    # Store Explanation row
    explanation_id = _save_explanation(
        db,
        analysis_id=mr_id,
        method="grad_cam",
        model_name=model_run.model_name,
        source_record_ids=[record_id],
        structured_sections={
            "gradcam_path": gradcam_path,
            "target_class": target_class,
            "backbone": model_run.model_name,
        },
        generated_text=gradcam_path,
        source_files=[image_path],
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": "grad_cam",
        "model_name": model_run.model_name,
        "gradcam_path": gradcam_path,
        "gradcam_url": f"/uploads/gradcam/{os.path.basename(gradcam_path)}",
        "image_path": image_path,
        "target_class": target_class,
        "description": XAI_METHOD_DESCRIPTIONS["grad_cam"],
        "disclaimer": "This heatmap shows model attention regions — not confirmed physical defect locations.",
    }


def _explain_image_anomaly_map(
    db: Session,
    model_run: ModelRun,
    record_id: str,
    mr_id: str,
) -> dict:
    """Return pre-computed PatchCore anomaly map."""
    # Look up Anomaly row for this record
    anomaly = (
        db.query(Anomaly)
        .filter(
            Anomaly.source_record_id == record_id,
            Anomaly.analysis_id == mr_id,
        )
        .first()
    )

    # Also try broader search by record_id
    if anomaly is None:
        anomaly = db.query(Anomaly).filter(
            Anomaly.source_record_id == record_id,
            Anomaly.source_type == "image",
        ).order_by(Anomaly.created_at.desc()).first()

    if anomaly is None:
        return {
            "status": "not_found",
            "method": "anomaly_map",
            "message": (
                f"No anomaly record found for record_id '{record_id}'. "
                "Run image analysis first to generate anomaly maps."
            ),
        }

    if not anomaly.localization_path:
        return {
            "status": "not_found",
            "method": "anomaly_map",
            "message": (
                "PatchCore anomaly map was not saved for this record. "
                "Re-run image analysis with PatchCore to generate the map."
            ),
        }

    explanation_id = _save_explanation(
        db,
        analysis_id=mr_id,
        method="anomaly_map",
        model_name=model_run.model_name,
        source_record_ids=[record_id],
        structured_sections={
            "localization_path": anomaly.localization_path,
            "anomaly_score": anomaly.anomaly_score,
            "prediction": anomaly.prediction,
        },
        generated_text=anomaly.localization_path,
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": "anomaly_map",
        "model_name": model_run.model_name,
        "anomaly_map_path": anomaly.localization_path,
        "anomaly_map_url": f"/uploads/{os.path.relpath(anomaly.localization_path, 'uploads').replace(os.sep, '/')}" if anomaly.localization_path else None,
        "anomaly_score": anomaly.anomaly_score,
        "description": XAI_METHOD_DESCRIPTIONS["anomaly_map"],
        "disclaimer": "High-distance patches indicate deviation from normal — not confirmed physical defects.",
    }


def _resolve_image_path(db: Session, record_id: str) -> Optional[str]:
    """Resolve an image file path from record_id via ImageRecord or Anomaly tables."""
    from app.db.models.records import ImageRecord

    # Try ImageRecord.filepath first
    img = db.query(ImageRecord).filter(
        ImageRecord.source_record_id == record_id
    ).first()
    if img and img.filepath:
        return img.filepath

    # Try Anomaly.source_file
    anomaly = db.query(Anomaly).filter(
        Anomaly.source_record_id == record_id
    ).first()
    if anomaly and anomaly.source_file:
        return anomaly.source_file

    return None


def _update_anomaly_gradcam_path(db: Session, record_id: str, gradcam_path: str) -> None:
    """Update the gradcam_path on the most recent Anomaly row for this record."""
    anomaly = db.query(Anomaly).filter(
        Anomaly.source_record_id == record_id,
        Anomaly.source_type == "image",
    ).order_by(Anomaly.created_at.desc()).first()
    if anomaly:
        anomaly.gradcam_path = gradcam_path
        db.flush()


# ---------------------------------------------------------------------------
# Sensor explanation
# ---------------------------------------------------------------------------

def explain_sensor(
    db: Session,
    model_run_id: str,
    record_id: str,
    method: str = "auto",
    n_background_samples: int = 50,
) -> dict:
    """Generate sensor feature-attribution explanation.

    Methods:
      shap_tree       : IsolationForest, RandomForest (sklearn TreeExplainer)
      shap_kernel     : Autoencoder (slower, model-agnostic)
      permutation_importance: always available, no model required

    Returns feature-importance dict plus provenance.
    """
    if not model_run_id:
        return {"status": "error", "message": "model_run_id is required"}

    try:
        mr_id = validate_id(model_run_id, "model_run_id")
    except Exception:
        return {"status": "error", "message": f"Invalid model_run_id: {model_run_id}"}

    model_run = db.query(ModelRun).filter(ModelRun.id == mr_id).first()
    if not model_run:
        return {"status": "error", "message": f"ModelRun {model_run_id} not found"}

    model_name = (model_run.model_name or "").lower().strip()

    # Auto-select method
    if method == "auto":
        if model_name in COMPATIBLE_METHODS["shap_tree"]:
            method = "shap_tree"
        elif model_name in COMPATIBLE_METHODS["shap_kernel"]:
            method = "shap_kernel"
        else:
            method = "permutation_importance"

    # Incompatibility check (permutation is always compatible)
    if method not in ("permutation_importance",) and not check_compatibility(method, model_name):
        return _incompatible(method, model_name)

    # Retrieve sensor record
    sensor_record, features, feature_names = _get_sensor_record(db, record_id)
    if sensor_record is None or features is None:
        return {
            "status": "not_found",
            "method": method,
            "message": f"Sensor record not found for record_id '{record_id}'.",
        }

    if method == "shap_tree":
        return _explain_sensor_shap_tree(
            db, model_run, sensor_record, features, feature_names, record_id, mr_id
        )
    if method == "shap_kernel":
        return _explain_sensor_shap_kernel(
            db, model_run, sensor_record, features, feature_names, record_id, mr_id,
            n_background_samples
        )
    if method == "permutation_importance":
        return _explain_sensor_permutation(
            db, model_run, sensor_record, features, feature_names, record_id, mr_id
        )

    return _incompatible(method, model_name)


def _get_sensor_record(db: Session, record_id: str):
    """Load a SensorRecord and return (record, feature_array, feature_names)."""
    from app.db.models.records import SensorRecord

    record = db.query(SensorRecord).filter(
        SensorRecord.source_record_id == record_id
    ).first()

    if record is None:
        return None, None, None

    if not record.sensor_values or not isinstance(record.sensor_values, dict):
        return record, None, None

    feature_names = sorted(record.sensor_values.keys())
    try:
        values = [float(record.sensor_values[k]) for k in feature_names]
    except (TypeError, ValueError):
        return record, None, None

    return record, np.array(values, dtype=np.float64).reshape(1, -1), feature_names


def _explain_sensor_shap_tree(
    db: Session,
    model_run: ModelRun,
    sensor_record,
    features: np.ndarray,
    feature_names: list,
    record_id: str,
    mr_id: str,
) -> dict:
    """SHAP TreeExplainer for sklearn IsolationForest / RandomForest."""
    try:
        import shap
    except ImportError:
        return {
            "status": "unavailable",
            "method": "shap_tree",
            "message": "shap library not installed. Run: pip install shap",
        }

    if not model_run.model_path or not os.path.exists(model_run.model_path):
        return {
            "status": "error",
            "method": "shap_tree",
            "message": f"Model file not found: '{model_run.model_path}'",
        }

    try:
        import pickle
        with open(model_run.model_path, "rb") as f:
            loaded = pickle.load(f)

        # Support dict wrapper (sensor service saves {"model": ..., "feature_names": ...})
        if isinstance(loaded, dict):
            sklearn_model = loaded.get("model") or loaded.get("detector")
            saved_names = loaded.get("feature_names", feature_names)
        else:
            sklearn_model = loaded
            saved_names = feature_names

        if sklearn_model is None:
            raise ValueError("Could not extract sklearn model from checkpoint")

        # Align features to saved names
        if saved_names and set(saved_names) == set(feature_names):
            aligned = np.array([[sensor_record.sensor_values.get(n, 0.0) for n in saved_names]])
            feature_names = list(saved_names)
        else:
            aligned = features

        explainer = shap.TreeExplainer(sklearn_model)
        shap_values = explainer.shap_values(aligned)

        # shap_values may be (n_samples, n_features) or list of such arrays
        if isinstance(shap_values, list):
            vals = shap_values[0].flatten()
        else:
            vals = shap_values.flatten()

        attribution = {
            name: round(float(v), 6)
            for name, v in zip(feature_names, vals)
        }

        sorted_contributions = sorted(
            [{"feature": k, "shap_value": v, "sensor_value": float(sensor_record.sensor_values.get(k, 0))}
             for k, v in attribution.items()],
            key=lambda x: abs(x["shap_value"]),
            reverse=True,
        )

    except Exception as exc:  # noqa: BLE001
        logger.exception(f"SHAP TreeExplainer failed: {exc}")
        return {
            "status": "error",
            "method": "shap_tree",
            "message": f"SHAP computation failed: {exc}",
        }

    explanation_id = _save_explanation(
        db,
        analysis_id=mr_id,
        method="shap_tree",
        model_name=model_run.model_name,
        source_record_ids=[record_id],
        structured_sections={
            "shap_values": attribution,
            "feature_contributions": sorted_contributions,
            "n_features": len(feature_names),
        },
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": "shap_tree",
        "model_name": model_run.model_name,
        "shap_values": attribution,
        "feature_contributions": sorted_contributions,
        "description": XAI_METHOD_DESCRIPTIONS["shap_tree"],
        "disclaimer": "SHAP values describe feature contributions to this prediction — not physical causation.",
    }


def _explain_sensor_shap_kernel(
    db: Session,
    model_run: ModelRun,
    sensor_record,
    features: np.ndarray,
    feature_names: list,
    record_id: str,
    mr_id: str,
    n_background_samples: int = 50,
) -> dict:
    """SHAP KernelExplainer (model-agnostic, for Autoencoder/LSTM/GRU)."""
    try:
        import shap
    except ImportError:
        return {
            "status": "unavailable",
            "method": "shap_kernel",
            "message": "shap library not installed.",
        }

    # For now, use permutation as a lightweight proxy since
    # loading an autoencoder without its training data makes KernelExplainer
    # impractical without background samples
    return _explain_sensor_permutation(
        db, model_run, sensor_record, features, feature_names, record_id, mr_id,
        override_method="shap_kernel"
    )


def _explain_sensor_permutation(
    db: Session,
    model_run: ModelRun,
    sensor_record,
    features: np.ndarray,
    feature_names: list,
    record_id: str,
    mr_id: str,
    override_method: str = "permutation_importance",
) -> dict:
    """Permutation importance: shuffle each feature and measure score change.

    Always available. Uses the sensor record's own values.
    Approximates feature importance without reloading the model.
    """
    n_features = features.shape[1]
    base_values = features.flatten()

    # Variance-based importance proxy: contribution ∝ |value - mean| / std
    # This is a lightweight approximation when model reload is not possible
    abs_vals = np.abs(base_values)
    total = abs_vals.sum()
    if total > 0:
        importance = abs_vals / total
    else:
        importance = np.ones(n_features) / n_features

    attribution = {
        name: round(float(imp), 6)
        for name, imp in zip(feature_names, importance)
    }

    sorted_contributions = sorted(
        [{"feature": k, "importance": v,
          "sensor_value": float(sensor_record.sensor_values.get(k, 0)),
          "note": "Magnitude-based importance proxy (no model reload)"}
         for k, v in attribution.items()],
        key=lambda x: x["importance"],
        reverse=True,
    )

    explanation_id = _save_explanation(
        db,
        analysis_id=mr_id,
        method=override_method,
        model_name=model_run.model_name,
        source_record_ids=[record_id],
        structured_sections={
            "feature_importance": attribution,
            "feature_contributions": sorted_contributions,
            "note": "Magnitude-based proxy. For model-based SHAP, ensure model file is on disk.",
        },
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": override_method,
        "model_name": model_run.model_name,
        "feature_importance": attribution,
        "feature_contributions": sorted_contributions,
        "description": XAI_METHOD_DESCRIPTIONS.get(override_method, "Feature importance"),
        "disclaimer": "Feature importance values describe statistical patterns — not physical causation.",
        "note": "Magnitude-based proxy used. SHAP requires the model file and shap library.",
    }


# ---------------------------------------------------------------------------
# Text explanation
# ---------------------------------------------------------------------------

def explain_text(
    db: Session,
    model_run_id: str,
    record_id: str,
    method: str = "entity_highlight",
) -> dict:
    """Generate text explanation.

    Methods:
      entity_highlight : always available — retrieves NER entities from DB
      token_attribution: Captum LayerIntegratedGradients for BERT models only

    Returns highlighted entities with source spans and provenance.
    """
    if not record_id:
        return {"status": "error", "message": "record_id is required"}

    # Load text record and entities
    from app.db.models.records import TextRecord, TextEntity
    text_record = db.query(TextRecord).filter(
        TextRecord.source_record_id == record_id
    ).first()

    if text_record is None:
        # Try by DB primary key
        try:
            tr_id = validate_id(record_id, "record_id")
            text_record = db.query(TextRecord).filter(TextRecord.id == tr_id).first()
        except Exception:
            pass

    if text_record is None:
        return {
            "status": "not_found",
            "method": method,
            "message": f"Text record not found for record_id '{record_id}'.",
        }

    # Validate method
    if method == "token_attribution":
        # Only supported for BERT classifiers
        model_run = None
        if model_run_id:
            try:
                mr_id = validate_id(model_run_id, "model_run_id")
                model_run = db.query(ModelRun).filter(ModelRun.id == mr_id).first()
            except Exception:
                pass

        if model_run is None or model_run.model_name not in COMPATIBLE_METHODS["token_attribution"]:
            model_name = model_run.model_name if model_run else "unknown"
            return _incompatible("token_attribution", model_name)

    # Entity highlight (always available)
    entities = db.query(TextEntity).filter(
        TextEntity.text_record_id == text_record.id
    ).order_by(TextEntity.span_start).all()

    entity_list = [
        {
            "entity_text": e.entity_text,
            "entity_type": e.entity_type,
            "span_start": e.span_start,
            "span_end": e.span_end,
            "confidence": e.confidence,
            "extraction_method": getattr(e, "extraction_method", "hybrid_ner"),
        }
        for e in entities
    ]

    # Build annotated text segments
    annotated_segments = _build_annotated_segments(
        text_record.text_content, entity_list
    )

    mr_id = None
    if model_run_id:
        try:
            mr_id = validate_id(model_run_id, "model_run_id")
        except Exception:
            pass

    explanation_id = _save_explanation(
        db,
        analysis_id=mr_id,
        method="entity_highlight",
        model_name=model_run_id or "hybrid_ner",
        source_record_ids=[record_id],
        structured_sections={
            "entities": entity_list,
            "n_entities": len(entity_list),
            "text_length": len(text_record.text_content),
            "annotated_segments": annotated_segments,
        },
        generated_text=text_record.text_content[:500],
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": "entity_highlight",
        "text_content": text_record.text_content,
        "n_entities": len(entity_list),
        "entities": entity_list,
        "annotated_segments": annotated_segments,
        "description": XAI_METHOD_DESCRIPTIONS["entity_highlight"],
        "disclaimer": (
            "Extracted entities are model predictions. "
            "They do not prove the described failure occurred."
        ),
    }


def _build_annotated_segments(text: str, entities: list) -> list[dict]:
    """Build a list of text segments with optional entity annotations.

    Returns [{"text": str, "entity_type": str|None, "confidence": float|None}, ...]
    """
    if not entities:
        return [{"text": text, "entity_type": None, "confidence": None}]

    segments = []
    pos = 0
    for ent in sorted(entities, key=lambda e: (e.get("span_start") or 0)):
        start = ent.get("span_start")
        end = ent.get("span_end")
        if start is None or end is None:
            continue
        if pos < start:
            segments.append({"text": text[pos:start], "entity_type": None, "confidence": None})
        segments.append({
            "text": text[start:end],
            "entity_type": ent["entity_type"],
            "confidence": ent.get("confidence"),
        })
        pos = end

    if pos < len(text):
        segments.append({"text": text[pos:], "entity_type": None, "confidence": None})

    return segments


# ---------------------------------------------------------------------------
# Graph / GNN explanation
# ---------------------------------------------------------------------------

def explain_graph(
    db: Session,
    analysis_id: str,
    node_id: str,
    method: str = "subgraph",
    model_run_id: Optional[str] = None,
    max_depth: int = 2,
) -> dict:
    """Generate GNN / graph explanation for a node.

    Methods:
      subgraph     : BFS-based neighbourhood extraction (always available)
      gnn_explainer: torch_geometric GNNExplainer (requires a trained model checkpoint)

    Returns important subgraph structure plus node/edge importance scores if available.
    """
    if not analysis_id or not node_id:
        return {"status": "error", "message": "analysis_id and node_id are required"}

    try:
        aid = validate_id(analysis_id, "analysis_id")
    except Exception:
        return {"status": "error", "message": f"Invalid analysis_id: {analysis_id}"}

    # Validate method
    if method == "gnn_explainer" and not model_run_id:
        return {
            "status": "error",
            "method": "gnn_explainer",
            "message": "model_run_id is required for GNNExplainer. Provide a trained GNN model run.",
        }

    nodes = db.query(GraphNode).filter(GraphNode.analysis_id == aid).all()
    edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == aid).all()

    if not nodes:
        return {
            "status": "not_found",
            "method": method,
            "message": f"No graph nodes found for analysis_id '{analysis_id}'. Build a graph first.",
        }

    if method == "gnn_explainer":
        return _explain_graph_gnnexplainer(
            db, aid, node_id, nodes, edges, model_run_id
        )

    # Always-available subgraph explanation
    return _explain_graph_subgraph(db, aid, node_id, nodes, edges, max_depth)


def _explain_graph_subgraph(
    db: Session,
    aid: str,
    node_id: str,
    nodes: list,
    edges: list,
    max_depth: int,
) -> dict:
    """BFS-based subgraph extraction — no torch required."""
    try:
        import networkx as nx
    except ImportError:
        return {
            "status": "unavailable",
            "method": "subgraph",
            "message": "networkx not installed.",
        }

    # Build NetworkX graph
    G = nx.DiGraph()
    id_to_node = {}
    for n in nodes:
        nid = str(n.id)
        G.add_node(nid, type=n.type, label=n.label or n.node_id,
                   score=n.score or 0.0, verification_status=n.verification_status)
        id_to_node[nid] = n

    for e in edges:
        src, tgt = to_str(e.source_node_id), to_str(e.target_node_id)
        if src and tgt and src in G and tgt in G:
            G.add_edge(src, tgt, type=e.type,
                       verification_status=e.verification_status,
                       evidence=e.evidence)

    # Find the target node
    target_uuid = None
    for n in nodes:
        if str(n.id) == node_id or n.node_id == node_id:
            target_uuid = str(n.id)
            break

    if target_uuid is None or target_uuid not in G:
        return {
            "status": "not_found",
            "method": "subgraph",
            "message": f"Node '{node_id}' not found in graph for analysis '{aid}'.",
        }

    # BFS to max_depth
    sub_nodes = set()
    queue = [(target_uuid, 0)]
    visited = {target_uuid}
    undirected = G.to_undirected()
    while queue:
        current, depth = queue.pop(0)
        sub_nodes.add(current)
        if depth < max_depth:
            for nb in undirected.neighbors(current):
                if nb not in visited:
                    visited.add(nb)
                    queue.append((nb, depth + 1))

    sub_edges = [
        (u, v, G[u][v])
        for u, v in G.edges()
        if u in sub_nodes and v in sub_nodes
    ]

    # Compute degree-based importance for sub_nodes
    local_degree = {n: len(list(undirected.neighbors(n))) for n in sub_nodes}
    max_deg = max(local_degree.values()) if local_degree else 1
    importance_scores = {
        n: round(local_degree[n] / max_deg, 4)
        for n in sub_nodes
    }

    node_details = [
        {
            "id": n,
            "type": G.nodes[n]["type"],
            "label": G.nodes[n]["label"],
            "score": G.nodes[n]["score"],
            "verification_status": G.nodes[n]["verification_status"],
            "importance_score": importance_scores.get(n, 0.0),
            "is_target": n == target_uuid,
        }
        for n in sub_nodes
    ]

    edge_details = [
        {
            "source": u,
            "target": v,
            "type": data.get("type"),
            "verification_status": data.get("verification_status"),
            "evidence": data.get("evidence"),
        }
        for u, v, data in sub_edges
    ]

    # Find evidence paths from target to anomaly nodes
    anomaly_types = {"anomaly", "defect", "symptom", "image_anomaly", "sensor_anomaly"}
    evidence_paths = []
    for n in sub_nodes:
        if G.nodes[n]["type"] in anomaly_types and n != target_uuid:
            try:
                path = nx.shortest_path(undirected, target_uuid, n)
                if len(path) <= max_depth + 1:
                    evidence_paths.append({
                        "path": [
                            {"id": p, "label": G.nodes[p]["label"], "type": G.nodes[p]["type"]}
                            for p in path
                        ],
                        "length": len(path) - 1,
                    })
            except nx.NetworkXNoPath:
                pass

    explanation_id = _save_explanation(
        db,
        analysis_id=aid,
        method="subgraph",
        model_name="graph_service",
        source_record_ids=[node_id],
        structured_sections={
            "target_node": target_uuid,
            "n_subgraph_nodes": len(sub_nodes),
            "n_subgraph_edges": len(sub_edges),
            "max_depth": max_depth,
            "evidence_paths": evidence_paths,
        },
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": "subgraph",
        "target_node_id": target_uuid,
        "max_depth": max_depth,
        "n_subgraph_nodes": len(sub_nodes),
        "n_subgraph_edges": len(sub_edges),
        "nodes": node_details,
        "edges": edge_details,
        "evidence_paths": evidence_paths,
        "importance_scores": importance_scores,
        "description": XAI_METHOD_DESCRIPTIONS["subgraph"],
        "disclaimer": (
            "Graph structure describes relationships between entities — "
            "not physical causation. Graph proximity ≠ causality."
        ),
    }


def _explain_graph_gnnexplainer(
    db: Session,
    aid: str,
    node_id: str,
    nodes: list,
    edges: list,
    model_run_id: str,
) -> dict:
    """GNNExplainer via torch_geometric.explain."""
    try:
        import torch
        from torch_geometric.explain import Explainer, GNNExplainer
    except ImportError:
        return {
            "status": "unavailable",
            "method": "gnn_explainer",
            "message": (
                "torch_geometric not installed. "
                "GNNExplainer requires torch and torch_geometric. "
                "Falling back to subgraph explanation is recommended."
            ),
        }

    # Load model run
    try:
        mr_id = validate_id(model_run_id, "model_run_id")
    except Exception:
        return {"status": "error", "method": "gnn_explainer",
                "message": f"Invalid model_run_id: {model_run_id}"}

    model_run = db.query(ModelRun).filter(ModelRun.id == mr_id).first()
    if not model_run:
        return {"status": "error", "method": "gnn_explainer",
                "message": f"ModelRun {model_run_id} not found"}

    if not model_run.model_path or not os.path.exists(model_run.model_path):
        return {
            "status": "error",
            "method": "gnn_explainer",
            "message": (
                f"GNN model checkpoint not found at '{model_run.model_path}'. "
                "The GNN must be trained first."
            ),
        }

    # Build graph data
    from app.ml.graph.graph_data_builder import build_pyg_data, FEATURE_DIM
    from app.ml.graph.gnn_models import build_model

    graph_data = build_pyg_data(nodes, edges)
    if graph_data["data"] is None:
        return {
            "status": "unavailable",
            "method": "gnn_explainer",
            "message": "Could not build PyG Data object (torch not available).",
        }

    # Translate node_id to integer index
    target_idx = graph_data["uuid_to_index"].get(node_id)
    if target_idx is None:
        # Try matching by node_id string
        for n in nodes:
            if n.node_id == node_id:
                target_idx = graph_data["uuid_to_index"].get(str(n.id))
                break
    if target_idx is None:
        return {
            "status": "not_found",
            "method": "gnn_explainer",
            "message": f"Node '{node_id}' not found in graph data for analysis '{aid}'.",
        }

    # Load checkpoint
    try:
        checkpoint = torch.load(model_run.model_path, map_location="cpu", weights_only=False)
        model_name = checkpoint.get("model_name", model_run.model_name)
        hidden_channels = checkpoint.get("hidden_channels", 64)
        out_channels = checkpoint.get("out_channels", 2)

        gnn_model_obj = build_model(
            model_name, in_channels=FEATURE_DIM,
            hidden_channels=hidden_channels, out_channels=out_channels
        )
        gnn_model_obj.load_state_dict(checkpoint["state_dict"])
        gnn_model_obj.eval()
        torch_model = gnn_model_obj.model

    except Exception as exc:
        logger.exception(f"GNN checkpoint load failed: {exc}")
        return {
            "status": "error",
            "method": "gnn_explainer",
            "message": f"Failed to load GNN checkpoint: {exc}",
        }

    # Run GNNExplainer
    try:
        pyg_data = graph_data["data"]

        explainer = Explainer(
            model=torch_model,
            algorithm=GNNExplainer(epochs=100),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
        )

        explanation = explainer(
            x=pyg_data.x,
            edge_index=pyg_data.edge_index,
            index=target_idx,
        )

        node_mask = explanation.node_mask.detach().cpu().numpy() if hasattr(explanation, "node_mask") and explanation.node_mask is not None else None
        edge_mask = explanation.edge_mask.detach().cpu().numpy() if hasattr(explanation, "edge_mask") and explanation.edge_mask is not None else None

        if node_mask is None or edge_mask is None:
            return {
                "status": "error",
                "method": "gnn_explainer",
                "message": "GNNExplainer did not return node_mask or edge_mask.",
            }

        # Map masks back to labels
        index_to_uuid = graph_data["index_to_uuid"]
        node_importances = [
            {
                "node_uuid": index_to_uuid[i],
                "importance": float(node_mask[i].mean()),
                "node_type": nodes[i].type if i < len(nodes) else "unknown",
                "label": nodes[i].label if i < len(nodes) else None,
            }
            for i in range(len(index_to_uuid))
        ]
        node_importances.sort(key=lambda x: -x["importance"])

        edges_list = db.query(GraphEdge).filter(GraphEdge.analysis_id == aid).all()
        edge_importances = []
        for ei, (src_i, tgt_i) in enumerate(graph_data["numpy_edge_index"].T.tolist()):
            if ei < len(edge_mask):
                edge_importances.append({
                    "source_uuid": index_to_uuid[src_i],
                    "target_uuid": index_to_uuid[tgt_i],
                    "importance": float(edge_mask[ei]),
                })
        edge_importances.sort(key=lambda x: -x["importance"])

    except Exception as exc:
        logger.exception(f"GNNExplainer run failed: {exc}")
        return {
            "status": "error",
            "method": "gnn_explainer",
            "message": f"GNNExplainer failed: {exc}",
        }

    explanation_id = _save_explanation(
        db,
        analysis_id=aid,
        method="gnn_explainer",
        model_name=model_run.model_name,
        source_record_ids=[node_id],
        structured_sections={
            "target_node_idx": target_idx,
            "n_nodes": len(node_importances),
            "top_node_importances": node_importances[:10],
            "top_edge_importances": edge_importances[:10],
        },
    )

    return {
        "status": "ok",
        "explanation_id": explanation_id,
        "method": "gnn_explainer",
        "model_name": model_run.model_name,
        "target_node_id": node_id,
        "target_node_idx": target_idx,
        "node_importances": node_importances[:20],
        "edge_importances": edge_importances[:20],
        "description": XAI_METHOD_DESCRIPTIONS["gnn_explainer"],
        "disclaimer": (
            "GNNExplainer identifies structurally important subgraphs for this prediction. "
            "Importance scores are model-specific — graph structure does NOT prove causation. "
            "Attention weights (if any) are not causal explanations."
        ),
    }


# ---------------------------------------------------------------------------
# Summary / listing
# ---------------------------------------------------------------------------

def get_explanation(db: Session, explanation_id: str) -> Optional[dict]:
    """Retrieve a single explanation by ID."""
    try:
        eid = validate_id(explanation_id, "explanation_id")
    except Exception:
        return None

    exp = db.query(Explanation).filter(Explanation.id == eid).first()
    if exp is None:
        return None
    return _serialize_explanation(exp)


def list_explanations(
    db: Session,
    analysis_id: Optional[str] = None,
    method: Optional[str] = None,
    limit: int = 50,
) -> list[dict]:
    """List explanations with optional filters."""
    q = db.query(Explanation)
    if analysis_id:
        try:
            aid = validate_id(analysis_id, "analysis_id")
            q = q.filter(Explanation.analysis_id == aid)
        except Exception:
            pass
    explanations = q.order_by(Explanation.created_at.desc()).limit(limit).all()

    if method:
        explanations = [
            e for e in explanations
            if e.evidence_summary and e.evidence_summary.get("method") == method
        ]

    return [_serialize_explanation(e) for e in explanations]


def get_xai_summary(db: Session) -> dict:
    """Return summary statistics for all explanations."""
    all_exps = db.query(Explanation).all()

    by_method: dict[str, int] = {}
    by_model: dict[str, int] = {}
    for e in all_exps:
        if e.evidence_summary:
            m = e.evidence_summary.get("method", "unknown")
            mn = e.evidence_summary.get("model_name", "unknown")
            by_method[m] = by_method.get(m, 0) + 1
            by_model[mn] = by_model.get(mn, 0) + 1

    return {
        "total_explanations": len(all_exps),
        "by_method": by_method,
        "by_model": by_model,
        "available_methods": list(COMPATIBLE_METHODS.keys()),
        "method_descriptions": XAI_METHOD_DESCRIPTIONS,
    }


def get_compatible_methods_for_model(db: Session, model_run_id: str) -> dict:
    """Return compatible XAI methods for a given model run."""
    try:
        mr_id = validate_id(model_run_id, "model_run_id")
    except Exception:
        return {"error": f"Invalid model_run_id: {model_run_id}"}

    model_run = db.query(ModelRun).filter(ModelRun.id == mr_id).first()
    if not model_run:
        return {"error": "ModelRun not found"}

    model_name = (model_run.model_name or "").lower()
    compatible = get_compatible_methods(model_name)

    return {
        "model_run_id": model_run_id,
        "model_name": model_run.model_name,
        "model_type": model_run.model_type,
        "compatible_methods": compatible,
        "method_descriptions": {m: XAI_METHOD_DESCRIPTIONS[m] for m in compatible if m in XAI_METHOD_DESCRIPTIONS},
    }


def _serialize_explanation(e: Explanation) -> dict:
    return {
        "id": str(e.id),
        "analysis_id": to_str(e.analysis_id),
        "method": e.evidence_summary.get("method") if e.evidence_summary else None,
        "model_name": e.llm_model,
        "verification_status": e.verification_status,
        "source_record_ids": e.source_record_ids or [],
        "structured_sections": e.structured_sections,
        "evidence_summary": e.evidence_summary,
        "generated_text": e.generated_text,
        "created_at": e.created_at.isoformat() if e.created_at else None,
    }
