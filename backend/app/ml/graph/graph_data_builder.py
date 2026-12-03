"""Graph data preparation for GNN training and inference.

Converts SQLAlchemy GraphNode / GraphEdge rows into PyTorch Geometric Data objects.

Node feature encoding (configurable, default feature_dim depends on number of types):
  - One-hot encoding of node type (len = number of canonical node types)
  - anomaly_score float, normalised to [0, 1]      (from GraphNode.score)
  - degree (in + out), normalised                   (computed from edges)
  Total default feature_dim = n_types + 2

Edge features:
  - One-hot encoding of edge relationship type
  - Verification status encoding (verified=1.0, inferred=0.5, hypothetical=0.25, confirmed=1.0)

This module maintains a bidirectional mapping between:
  - GNN integer indices (0..N-1)
  - Original GraphNode DB primary-key UUIDs (str)
so that predictions can be mapped back to actual graph entities.

Scientific notes:
  - Only features that actually exist in the DB are used.
  - Missing score values default to 0.0.
  - Feature normalisation is based on the graph being prepared, not any external statistics.
  - Degree normalisation uses max degree in this graph, not any global constant.
  - Labels, if present, are passed in externally — this module does NOT fabricate labels.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("industrial_ai.graph_data_builder")

# Canonical node type list (same order as gnn_models.py context)
NODE_TYPE_ORDER = [
    "machine", "component", "sensor", "image_inspection", "image_anomaly",
    "sensor_observation", "sensor_anomaly", "text_report", "symptom", "defect",
    "failure_mode", "fault_code", "maintenance_action", "root_cause_candidate",
    "technical_document", "fusion_result", "anomaly",
]

EDGE_TYPE_ORDER = [
    "HAS_COMPONENT", "HAS_SENSOR", "INSPECTED_BY", "PRODUCED_IMAGE",
    "DESCRIBED_BY", "HAS_ANOMALY", "SHOWS_DEFECT", "HAS_SYMPTOM",
    "HAS_FAILURE_MODE", "ASSOCIATED_WITH", "POSSIBLE_CAUSE",
    "REQUIRES_INSPECTION", "RESOLVED_BY", "REPLACED_BY",
    "SUPPORTED_BY_DOCUMENT", "CORROBORATED_BY", "OBSERVED_DURING",
    "MATCHED_WITH",
]

VERIFICATION_WEIGHT = {
    "verified": 1.0,
    "confirmed": 1.0,
    "inferred": 0.5,
    "hypothetical": 0.25,
    "rejected": 0.0,
}

# Features = one-hot(node_type)[17] + normalised_score[1] + normalised_degree[1]
FEATURE_DIM = len(NODE_TYPE_ORDER) + 2


def build_pyg_data(
    nodes: list,
    edges: list,
    labels: Optional[dict] = None,
    node_id_field: str = "id",
):
    """Convert GraphNode / GraphEdge DB rows to a PyTorch Geometric Data object.

    Args:
        nodes: list of GraphNode ORM objects
        edges: list of GraphEdge ORM objects
        labels: optional dict mapping node UUID string → integer class label
                (None if no supervision is available)
        node_id_field: which field on GraphNode holds the primary key UUID
                       (always "id" for DB rows)

    Returns:
        dict with keys:
          "data"       : torch_geometric.data.Data object (or None if torch not available)
          "numpy_x"    : np.ndarray [n_nodes, FEATURE_DIM] — always returned
          "numpy_edge_index" : np.ndarray [2, n_edges]  — always returned
          "index_to_uuid"    : list[str] — position i → UUID string
          "uuid_to_index"    : dict[str, int] — UUID string → position
          "n_nodes"    : int
          "n_edges"    : int
          "feature_dim": int
          "has_labels" : bool
          "n_labelled" : int
    """
    if not nodes:
        return _empty_result()

    # Build index ↔ UUID mapping
    index_to_uuid: list[str] = [str(getattr(n, node_id_field)) for n in nodes]
    uuid_to_index: dict[str, int] = {uid: i for i, uid in enumerate(index_to_uuid)}

    n_nodes = len(nodes)

    # Degree computation (for normalisation)
    degree: dict[str, int] = {uid: 0 for uid in index_to_uuid}
    valid_edges: list[tuple[int, int]] = []
    for e in edges:
        src = str(e.source_node_id)
        tgt = str(e.target_node_id)
        if src in uuid_to_index and tgt in uuid_to_index:
            si, ti = uuid_to_index[src], uuid_to_index[tgt]
            valid_edges.append((si, ti))
            degree[src] = degree.get(src, 0) + 1
            degree[tgt] = degree.get(tgt, 0) + 1

    max_degree = max(degree.values()) if degree else 1
    if max_degree == 0:
        max_degree = 1

    # Node feature matrix: one-hot(type)[17] + score[1] + degree[1]
    type_to_idx = {t: i for i, t in enumerate(NODE_TYPE_ORDER)}
    n_types = len(NODE_TYPE_ORDER)
    feature_dim = FEATURE_DIM

    X = np.zeros((n_nodes, feature_dim), dtype=np.float32)
    for i, node in enumerate(nodes):
        # One-hot type encoding
        t_idx = type_to_idx.get(node.type, n_types - 1)  # fallback to last type ("anomaly")
        X[i, t_idx] = 1.0
        # Normalised anomaly score
        score = node.score if node.score is not None else 0.0
        X[i, n_types] = float(np.clip(score, 0.0, 1.0))
        # Normalised degree
        X[i, n_types + 1] = float(degree[index_to_uuid[i]]) / max_degree

    # Edge index
    if valid_edges:
        edge_index = np.array(valid_edges, dtype=np.int64).T  # shape [2, n_edges]
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)

    # Labels
    has_labels = labels is not None and len(labels) > 0
    n_labelled = 0
    y_array: Optional[np.ndarray] = None
    if has_labels:
        y_array = np.full(n_nodes, -1, dtype=np.int64)  # -1 = unlabelled
        for uid, lbl in labels.items():
            if uid in uuid_to_index:
                y_array[uuid_to_index[uid]] = int(lbl)
                n_labelled += 1

    # Build PyG Data if torch is available
    pyg_data = None
    try:
        import torch
        from torch_geometric.data import Data

        x_tensor = torch.tensor(X, dtype=torch.float)
        ei_tensor = torch.tensor(edge_index, dtype=torch.long)

        if has_labels and y_array is not None:
            y_tensor = torch.tensor(y_array, dtype=torch.long)
            pyg_data = Data(x=x_tensor, edge_index=ei_tensor, y=y_tensor)
        else:
            pyg_data = Data(x=x_tensor, edge_index=ei_tensor)

    except ImportError:
        logger.info("torch / torch_geometric not available — returning numpy arrays only")

    return {
        "data": pyg_data,
        "numpy_x": X,
        "numpy_edge_index": edge_index,
        "index_to_uuid": index_to_uuid,
        "uuid_to_index": uuid_to_index,
        "n_nodes": n_nodes,
        "n_edges": len(valid_edges),
        "feature_dim": feature_dim,
        "has_labels": has_labels,
        "n_labelled": n_labelled,
    }


def _empty_result() -> dict:
    """Return a consistent empty result when there are no nodes."""
    return {
        "data": None,
        "numpy_x": np.zeros((0, FEATURE_DIM), dtype=np.float32),
        "numpy_edge_index": np.zeros((2, 0), dtype=np.int64),
        "index_to_uuid": [],
        "uuid_to_index": {},
        "n_nodes": 0,
        "n_edges": 0,
        "feature_dim": FEATURE_DIM,
        "has_labels": False,
        "n_labelled": 0,
    }


def describe_graph(nodes: list, edges: list) -> dict:
    """Return a human-readable description of the graph's feature composition."""
    type_counts: dict[str, int] = {}
    n_with_score = 0
    for n in nodes:
        type_counts[n.type] = type_counts.get(n.type, 0) + 1
        if n.score is not None:
            n_with_score += 1

    return {
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "feature_dim": FEATURE_DIM,
        "node_types_present": sorted(type_counts.keys()),
        "node_type_counts": type_counts,
        "n_nodes_with_score": n_with_score,
        "features_used": [
            f"one_hot_node_type (dim={len(NODE_TYPE_ORDER)})",
            "normalised_anomaly_score (dim=1)",
            "normalised_degree (dim=1)",
        ],
        "features_not_available": [
            "text embeddings (not stored on GraphNode)",
            "image feature vectors (not stored on GraphNode)",
        ],
    }
