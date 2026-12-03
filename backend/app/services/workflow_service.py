"""Central shared workflow state derived from the uploaded dataset."""

from typing import Any
import os
import pandas as pd

from app.db.models.dataset import Dataset, DatasetFile, DatasetColumn, DatasetMapping
from app.db.models.ml import ModelRun
from app.db.models.analysis import GraphNode, GraphEdge, RootCauseCandidate


def get_current_workflow(db) -> dict[str, Any]:
    dataset = db.query(Dataset).order_by(Dataset.updated_at.desc(), Dataset.created_at.desc()).first()
    if not dataset:
        return {"dataset": None, "validation": None, "analyses": {}, "graph": None, "root_causes": [], "status": "awaiting_upload"}

    ds_id = str(dataset.id)
    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
    columns = db.query(DatasetColumn).filter(DatasetColumn.dataset_id == ds_id).all()
    mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    timestamp_columns: list[str] = []
    missing_values = 0
    duplicate_rows = 0
    fault_labels: list[str] = []

    for file in files:
        ext = (file.filepath.rsplit(".", 1)[-1] if "." in file.filepath else "").lower()
        if ext not in ("csv", "xlsx", "json", "parquet") or not os.path.exists(file.filepath):
            continue
        try:
            if ext == "csv": df = pd.read_csv(file.filepath)
            elif ext == "xlsx": df = pd.read_excel(file.filepath)
            elif ext == "json": df = pd.read_json(file.filepath)
            else: df = pd.read_parquet(file.filepath)
            numeric_features.extend([str(c) for c in df.select_dtypes(include="number").columns])
            categorical_features.extend([str(c) for c in df.select_dtypes(exclude="number").columns])
            for c in df.columns:
                name = str(c).lower()
                if any(k in name for k in ("timestamp", "date", "time")):
                    timestamp_columns.append(str(c))
            missing_values += int(df.isna().sum().sum())
            duplicate_rows += int(df.duplicated().sum())
        except Exception:
            continue

    numeric_features = list(dict.fromkeys(numeric_features))
    categorical_features = list(dict.fromkeys(categorical_features))
    timestamp_columns = list(dict.fromkeys(timestamp_columns))

    mapping_roles = {m.role: m.column_name for m in mappings}
    fault_label_col = mapping_roles.get("anomaly_label") or mapping_roles.get("root_cause_label") or mapping_roles.get("defect_label")
    if fault_label_col:
        fault_labels = [fault_label_col]

    latest_runs: dict[str, Any] = {}
    for model_type in ("image", "sensor", "text", "gnn", "multimodal"):
        run = db.query(ModelRun).filter(ModelRun.model_type == model_type).order_by(ModelRun.created_at.desc()).first()
        if run:
            latest_runs[model_type] = {
                "id": str(run.id), "name": run.model_name, "status": run.status,
                "dataset_ids": run.dataset_ids or [], "created_at": run.created_at.isoformat() if run.created_at else None,
            }

    graph_nodes = db.query(GraphNode).filter(GraphNode.analysis_id == dataset.id).count()
    graph_edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == dataset.id).count()
    root_causes = db.query(RootCauseCandidate).filter(RootCauseCandidate.analysis_id == dataset.id).order_by(RootCauseCandidate.rank).all()

    return {
        "dataset": {
            "id": ds_id, "name": dataset.name, "filename": files[0].original_filename if files else None,
            "type": dataset.type, "status": dataset.status, "n_records": dataset.n_records,
            "n_files": dataset.n_files, "created_at": dataset.created_at.isoformat() if dataset.created_at else None,
        },
        "validation": {
            "timestamp_columns": timestamp_columns,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "fault_labels": fault_labels,
            "columns": [{"name": c.column_name, "dtype": c.dtype, "missing": c.n_missing, "unique": c.n_unique} for c in columns],
            "mappings": [{"role": m.role, "column_name": m.column_name} for m in mappings],
        },
        "analyses": latest_runs,
        "graph": {"scope_id": ds_id, "n_nodes": graph_nodes, "n_edges": graph_edges},
        "root_causes": [{"id": str(r.id), "rank": r.rank, "score": r.score, "description": r.candidate_description,
                         "node_id": r.node_id, "model_name": r.model_name,
                         "supporting_nodes": r.supporting_nodes or [], "evidence_paths": r.evidence_paths or []}
                        for r in root_causes],
        "status": "ready" if graph_nodes > 0 else "dataset_ready",
    }
