"""One-click shared dataset workflow API."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError
from app.services.workflow_service import get_current_workflow

router = APIRouter()


@router.get("/current")
async def current_workflow(db: Session = Depends(get_db)):
    return create_response(get_current_workflow(db))


@router.post("/execute")
async def execute_current_workflow(db: Session = Depends(get_db)):
    """Execute the available real stages for the active uploaded dataset."""
    state = get_current_workflow(db)
    if not state["dataset"]:
        raise NotFoundError("Upload a CSV or Excel dataset first.")

    dataset_id = state["dataset"]["id"]
    validation = state["validation"] or {}
    results: dict = {"dataset_id": dataset_id, "stages": {}, "status": "completed"}

    # Sensor stage: only when actual numeric variables exist.
    if validation.get("numeric_features"):
        from app.services.sensor_service import run_sensor_analysis
        sensor = run_sensor_analysis(db, dataset_id, "isolation_forest", {"contamination": 0.05})
        results["stages"]["sensor"] = sensor

    # Text stage: only when actual text files or mapped text columns exist.
    text_files = validation.get("has_text_files") if isinstance(validation, dict) else False
    if text_files:
        from app.services.text_service import run_text_analysis
        results["stages"]["text"] = run_text_analysis(db, dataset_id, "all-MiniLM-L6-v2", {"max_records": 500})

    # Correlation graph: actual numeric sensor relationships only.
    from app.services.correlation_graph_service import build_active_correlation_graph
    graph = build_active_correlation_graph(db, 0.5)
    results["stages"]["graph"] = graph

    # Root-cause stage: only when graph nodes and candidate ranking can be applied.
    if graph.get("n_nodes", 0) >= 2:
        from app.services.gnn_service import rank_root_causes
        try:
            ranked = rank_root_causes(db, graph["scope_id"], "exploratory", 10)
            results["stages"]["root_cause"] = ranked
        except Exception as exc:
            results["stages"]["root_cause"] = {"status": "failed", "error": str(exc)}

    results["workflow"] = get_current_workflow(db)
    return create_response(results)
