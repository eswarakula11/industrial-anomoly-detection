"""Explainability (XAI) endpoints — Phase 10.

All endpoints follow the { status, data, error } envelope pattern.

Supported methods:
  Image:   grad_cam, anomaly_map
  Sensor:  shap_tree, shap_kernel, permutation_importance
  Text:    entity_highlight, token_attribution (BERT only)
  Graph:   subgraph, gnn_explainer

Scientific integrity:
  - Incompatible method/model combos → {"status": "incompatible", "message": "..."}
  - No fabricated attribution values
  - Feature importance ≠ physical causation
  - All explanations persist to DB with provenance
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.services.explainability_service import (
    explain_image,
    explain_sensor,
    explain_text,
    explain_graph,
    get_explanation,
    list_explanations,
    get_xai_summary,
    get_compatible_methods_for_model,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# General / summary
# ---------------------------------------------------------------------------

@router.get("/summary")
async def xai_summary(db: Session = Depends(get_db)):
    """Return statistics about all persisted explanations."""
    return create_response(get_xai_summary(db))


@router.get("/methods")
async def list_xai_methods():
    """Return all available XAI methods and their descriptions."""
    from app.services.explainability_service import XAI_METHOD_DESCRIPTIONS, COMPATIBLE_METHODS
    return create_response({
        "methods": [
            {
                "id": method,
                "description": XAI_METHOD_DESCRIPTIONS.get(method, ""),
                "compatible_models": list(model_set) if "*" not in model_set else ["all"],
            }
            for method, model_set in COMPATIBLE_METHODS.items()
        ]
    })


@router.get("/compatible-methods")
async def compatible_methods(
    model_run_id: str = Query(..., description="ModelRun UUID"),
    db: Session = Depends(get_db),
):
    """Return XAI methods compatible with the given model run."""
    result = get_compatible_methods_for_model(db, model_run_id)
    if "error" in result:
        raise NotFoundError(result["error"])
    return create_response(result)


@router.get("/explanations")
async def list_all_explanations(
    analysis_id: Optional[str] = None,
    method: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """List persisted explanations with optional filters."""
    return create_response(list_explanations(db, analysis_id=analysis_id,
                                             method=method, limit=limit))


@router.get("/explanations/{explanation_id}")
async def get_explanation_endpoint(explanation_id: str, db: Session = Depends(get_db)):
    """Get a single explanation by ID."""
    exp = get_explanation(db, explanation_id)
    if exp is None:
        raise NotFoundError(f"Explanation {explanation_id} not found")
    return create_response(exp)


# ---------------------------------------------------------------------------
# Image explanation
# ---------------------------------------------------------------------------

@router.post("/image/explain")
async def explain_image_endpoint(body: dict, db: Session = Depends(get_db)):
    """Generate image explanation.

    Body:
      model_run_id (required)  : UUID of a completed image ModelRun
      record_id (required)     : source_record_id of the image
      method: "auto" | "grad_cam" | "anomaly_map"  (default: "auto")
      target_class: int (optional, for Grad-CAM — uses predicted class if None)

    - grad_cam   : CNN classifiers (ResNet18/50, EfficientNet-B0)
    - anomaly_map: PatchCore (returns pre-computed localization_path)
    - Incompatible combinations return {"status": "incompatible", ...}
    """
    model_run_id = body.get("model_run_id", "")
    record_id = body.get("record_id", "")
    method = body.get("method", "auto")
    target_class = body.get("target_class")

    if not record_id:
        raise ValidationError("record_id is required")

    result = explain_image(db, model_run_id, record_id, method=method,
                           target_class=target_class)
    return create_response(result)


@router.get("/image/explain/{explanation_id}")
async def get_image_explanation(explanation_id: str, db: Session = Depends(get_db)):
    """Get a previously generated image explanation."""
    exp = get_explanation(db, explanation_id)
    if exp is None:
        raise NotFoundError(f"Explanation {explanation_id} not found")
    return create_response(exp)


# ---------------------------------------------------------------------------
# Sensor explanation
# ---------------------------------------------------------------------------

@router.post("/sensor/explain")
async def explain_sensor_endpoint(body: dict, db: Session = Depends(get_db)):
    """Generate sensor feature-attribution explanation.

    Body:
      model_run_id (required): UUID of a sensor ModelRun
      record_id (required)   : source_record_id of a SensorRecord
      method: "auto" | "shap_tree" | "shap_kernel" | "permutation_importance"

    - shap_tree   : IsolationForest, RandomForest (requires shap library)
    - shap_kernel : Autoencoder (requires shap library)
    - permutation_importance: always available, magnitude-based
    """
    model_run_id = body.get("model_run_id", "")
    record_id = body.get("record_id", "")
    method = body.get("method", "auto")
    n_bg = int(body.get("n_background_samples", 50))

    if not record_id:
        raise ValidationError("record_id is required")

    result = explain_sensor(db, model_run_id, record_id, method=method,
                            n_background_samples=n_bg)
    return create_response(result)


@router.get("/sensor/explain/{explanation_id}")
async def get_sensor_explanation(explanation_id: str, db: Session = Depends(get_db)):
    """Get a previously generated sensor explanation."""
    exp = get_explanation(db, explanation_id)
    if exp is None:
        raise NotFoundError(f"Explanation {explanation_id} not found")
    return create_response(exp)


# ---------------------------------------------------------------------------
# Text explanation
# ---------------------------------------------------------------------------

@router.post("/text/explain")
async def explain_text_endpoint(body: dict, db: Session = Depends(get_db)):
    """Generate text explanation.

    Body:
      record_id (required)   : source_record_id of a TextRecord
      model_run_id (optional): UUID of a text ModelRun (required for token_attribution)
      method: "entity_highlight" | "token_attribution"  (default: "entity_highlight")

    - entity_highlight : always available — retrieves NER entities from DB
    - token_attribution: BERT classifiers only (Captum LayerIntegratedGradients)
    """
    record_id = body.get("record_id", "")
    model_run_id = body.get("model_run_id", "")
    method = body.get("method", "entity_highlight")

    if not record_id:
        raise ValidationError("record_id is required")

    result = explain_text(db, model_run_id, record_id, method=method)
    return create_response(result)


@router.get("/text/explain/{explanation_id}")
async def get_text_explanation(explanation_id: str, db: Session = Depends(get_db)):
    """Get a previously generated text explanation."""
    exp = get_explanation(db, explanation_id)
    if exp is None:
        raise NotFoundError(f"Explanation {explanation_id} not found")
    return create_response(exp)


# ---------------------------------------------------------------------------
# Graph / GNN explanation
# ---------------------------------------------------------------------------

@router.post("/gnn/explain")
async def explain_graph_endpoint(body: dict, db: Session = Depends(get_db)):
    """Generate GNN / graph explanation for a node.

    Body:
      analysis_id (required): UUID of graph analysis
      node_id (required)    : UUID or node_id string of the target node
      method: "subgraph" | "gnn_explainer"  (default: "subgraph")
      model_run_id          : required for gnn_explainer method
      max_depth: int        : BFS depth for subgraph method (default: 2)

    - subgraph    : BFS neighbourhood extraction — always available
    - gnn_explainer: torch_geometric GNNExplainer — requires trained model checkpoint
    """
    analysis_id = body.get("analysis_id", "")
    node_id = body.get("node_id", "")
    method = body.get("method", "subgraph")
    model_run_id = body.get("model_run_id")
    max_depth = int(body.get("max_depth", 2))

    if not analysis_id:
        raise ValidationError("analysis_id is required")
    if not node_id:
        raise ValidationError("node_id is required")

    result = explain_graph(db, analysis_id, node_id, method=method,
                           model_run_id=model_run_id, max_depth=max_depth)
    return create_response(result)


@router.get("/gnn/explain/{explanation_id}")
async def get_graph_explanation(explanation_id: str, db: Session = Depends(get_db)):
    """Get a previously generated graph explanation."""
    exp = get_explanation(db, explanation_id)
    if exp is None:
        raise NotFoundError(f"Explanation {explanation_id} not found")
    return create_response(exp)


# ---------------------------------------------------------------------------
# Legacy compatibility (Phase 2 endpoints — keep routing working)
# ---------------------------------------------------------------------------

@router.post("/image")
async def explain_image_legacy(body: dict, db: Session = Depends(get_db)):
    """Legacy endpoint — use /image/explain instead."""
    # Support legacy format: model_path + image_path
    model_path = body.get("model_path", "")
    image_path = body.get("image_path", "")
    target_class = body.get("target_class")

    if not model_path and not body.get("model_run_id"):
        return create_response({"status": "error", "message": "model_run_id or model_path required"})

    return await explain_image_endpoint(body, db)


@router.post("/sensor")
async def explain_sensor_legacy(body: dict, db: Session = Depends(get_db)):
    """Legacy endpoint — use /sensor/explain instead."""
    return await explain_sensor_endpoint(body, db)


@router.post("/text")
async def explain_text_legacy(body: dict, db: Session = Depends(get_db)):
    """Legacy endpoint — use /text/explain instead."""
    return await explain_text_endpoint(body, db)


@router.post("/graph")
async def explain_graph_legacy(body: dict, db: Session = Depends(get_db)):
    """Legacy endpoint — use /gnn/explain instead."""
    return await explain_graph_endpoint(body, db)
