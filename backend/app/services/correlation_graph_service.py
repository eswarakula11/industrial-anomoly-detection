"""Build a real relationship graph from the active uploaded dataset."""

import os
import pandas as pd
import numpy as np


def build_active_correlation_graph(db, threshold: float = 0.5, method: str = "pearson") -> dict:
    from app.db.models.dataset import Dataset, DatasetFile
    from app.db.models.analysis import GraphNode, GraphEdge

    threshold = max(0.0, min(1.0, float(threshold)))
    method = method.lower().strip()
    if method not in ("pearson", "spearman", "mutual_information"):
        return {"status": "invalid_method", "scope_id": None, "nodes": [], "edges": [],
                "message": "Method must be pearson, spearman, or mutual_information."}

    dataset = db.query(Dataset).order_by(Dataset.updated_at.desc(), Dataset.created_at.desc()).first()
    if not dataset:
        return {"status": "awaiting_upload", "scope_id": None, "nodes": [], "edges": [],
                "message": "Upload a CSV or Excel dataset first.", "dataset_filename": None,
                "sensor_columns": [], "n_valid_observations": 0}

    scope_id = dataset.id
    frames: list[pd.DataFrame] = []
    source_filenames: list[str] = []

    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == str(dataset.id)).all()
    for file in files:
        ext = (file.filepath.rsplit(".", 1)[-1] if "." in file.filepath else "").lower()
        if ext not in ("csv", "xlsx", "xls") or not os.path.exists(file.filepath):
            continue
        try:
            frame = pd.read_csv(file.filepath) if ext == "csv" else pd.read_excel(file.filepath)
            frames.append(frame)
            source_filenames.append(file.original_filename or file.filename)
        except Exception as exc:
            return {"status": "invalid_dataset_file", "scope_id": str(scope_id), "nodes": [], "edges": [],
                    "message": f"Unable to read uploaded dataset file: {exc}",
                    "dataset_filename": file.original_filename or file.filename,
                    "sensor_columns": [], "n_valid_observations": 0}

    if not frames:
        return {"status": "unsupported_file", "scope_id": str(scope_id), "nodes": [], "edges": [],
                "message": "No readable CSV or XLS/XLSX file was found for the active dataset.",
                "dataset_filename": None, "sensor_columns": [], "n_valid_observations": 0}

    combined = pd.concat(frames, axis=0, ignore_index=True)
    numeric = combined.select_dtypes(include=[np.number]).copy()
    numeric_columns = [str(c) for c in numeric.columns]

    # Remove columns with no variability or no valid observations; they cannot form genuine relationships.
    selected: list[str] = []
    for column in numeric_columns:
        series = pd.to_numeric(numeric[column], errors="coerce").dropna()
        if len(series) >= 2 and float(series.nunique()) >= 2:
            selected.append(column)

    if len(selected) < 2:
        return {"status": "insufficient_numeric_features", "scope_id": str(scope_id), "nodes": [], "edges": [],
                "message": "At least two numeric columns with at least two valid, varying observations are required.",
                "dataset_filename": source_filenames[0] if source_filenames else dataset.name,
                "sensor_columns": selected,
                "n_valid_observations": int(len(combined.dropna(subset=selected))) if selected else 0,
                "method": method, "threshold": threshold}

    numeric = numeric[selected].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    n_valid_observations = int(numeric.dropna(how="all").shape[0])

    relationship: dict[tuple[str, str], float] = {}
    if method == "pearson":
        matrix = numeric.corr(method="pearson", min_periods=2).fillna(0.0)
        for i, left in enumerate(selected):
            for right in selected[i + 1:]:
                if left in matrix.columns and right in matrix.columns:
                    relationship[(left, right)] = float(matrix.loc[left, right])
    elif method == "spearman":
        matrix = numeric.corr(method="spearman", min_periods=2).fillna(0.0)
        for i, left in enumerate(selected):
            for right in selected[i + 1:]:
                if left in matrix.columns and right in matrix.columns:
                    relationship[(left, right)] = float(matrix.loc[left, right])
    else:
        try:
            from sklearn.feature_selection import mutual_info_regression
        except Exception:
            return {"status": "dependency_unavailable", "scope_id": str(scope_id), "nodes": [], "edges": [],
                    "message": "Mutual information requires scikit-learn.",
                    "dataset_filename": source_filenames[0] if source_filenames else dataset.name,
                    "sensor_columns": selected, "n_valid_observations": n_valid_observations,
                    "method": method, "threshold": threshold}
        for i, left in enumerate(selected):
            for right in selected[i + 1:]:
                pair = numeric[[left, right]].dropna()
                if len(pair) < 2:
                    continue
                mi = mutual_info_regression(pair[[left]], pair[right], random_state=42)[0]
                normalized = float(mi / (1.0 + mi))
                relationship[(left, right)] = normalized

    db.query(GraphEdge).filter(GraphEdge.analysis_id == scope_id).delete()
    db.query(GraphNode).filter(GraphNode.analysis_id == scope_id).delete()
    db.flush()

    nodes = []
    cache = {}
    for column in selected:
        series = numeric[column].dropna()
        node = GraphNode(
            analysis_id=scope_id,
            node_id=f"sensor::{column}",
            type="sensor",
            label=column,
            verification_status="verified",
            evidence=(f"Actual numeric sensor column; mean={float(series.mean()) if len(series) else 0:.6g}; "
                      f"valid={len(series)}; missing={int(combined[column].isna().sum()) if column in combined.columns else 0}"),
            score=float(series.mean()) if len(series) else None,
        )
        db.add(node)
        db.flush()
        cache[column] = node
        nodes.append({"id": str(node.id), "node_id": node.node_id, "label": column,
                      "valid_observations": int(len(series)),
                      "missing_observations": int(combined[column].isna().sum()) if column in combined.columns else 0,
                      "mean": float(series.mean()) if len(series) else None,
                      "min": float(series.min()) if len(series) else None,
                      "max": float(series.max()) if len(series) else None})

    edges = []
    for (left, right), weight in relationship.items():
        if abs(weight) < threshold:
            continue
        left_node = cache[left]
        right_node = cache[right]
        edge = GraphEdge(
            analysis_id=scope_id,
            source_node_id=left_node.id,
            target_node_id=right_node.id,
            type="CORRELATED_WITH" if method != "mutual_information" else "MI_RELATED_TO",
            verification_status="verified",
            confidence=abs(weight),
            evidence=f"{method} relationship={weight:.6f}; valid pair observations={int(numeric[[left,right]].dropna().shape[0])}",
            provenance="actual_uploaded_dataset",
        )
        db.add(edge)
        db.flush()
        edges.append({"id": str(edge.id), "source": str(left_node.id), "target": str(right_node.id),
                      "type": edge.type, "weight": float(weight), "strength": abs(float(weight)),
                      "method": method,
                      "valid_observations": int(numeric[[left, right]].dropna().shape[0])})

    db.commit()
    return {"status": "completed", "scope_id": str(scope_id), "dataset_id": str(dataset.id),
            "dataset_name": dataset.name,
            "dataset_filename": source_filenames[0] if len(source_filenames) == 1 else source_filenames,
            "sensor_columns": selected, "n_valid_observations": n_valid_observations,
            "threshold": threshold, "method": method,
            "n_nodes": len(nodes), "n_edges": len(edges), "nodes": nodes, "edges": edges,
            "message": f"Built from {len(source_filenames)} uploaded file(s) using actual {method} relationships."}
