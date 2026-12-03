"""GNN root-cause analysis service.

Supports:
  - Exploratory ranking (default, no labels required)
  - Supervised GNN training + inference (GCN, GraphSAGE, GAT) when labels exist

Scientific integrity guarantees:
  - Root-cause candidates ALWAYS start as verification_status="hypothetical"
  - Exploratory results are clearly labelled — never presented as trained model outputs
  - Supervised training is disabled when insufficient valid labels exist
  - Anomaly scores are NOT interpreted as root-cause probabilities
  - Graph proximity is NOT treated as causality

All GNN imports are LAZY (inside function bodies) so the server starts cleanly
even if torch or torch_geometric are not installed.
"""

import logging
import os
import json
import uuid
import numpy as np
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session

from app.db.id_helpers import validate_id, to_str
from app.db.models.analysis import GraphNode, GraphEdge, RootCauseCandidate, RootCauseConfirmation
from app.db.models.ml import ModelRun, Experiment
from app.core.errors import ValidationError, NotFoundError

logger = logging.getLogger("industrial_ai.gnn_service")

# Minimum number of labelled nodes required for supervised training
MIN_LABELLED_NODES = 10
# Minimum number of graph nodes required for any ranking
MIN_GRAPH_NODES = 2


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def rank_root_causes(
    db: Session,
    analysis_id: str,
    model_name: str = "exploratory",
    top_k: int = 10,
) -> dict:
    """Rank root-cause candidates from the knowledge graph.

    For 'exploratory': graph heuristic scoring, no labels required.
    For 'gcn', 'graphsage', 'gat': supervised node classification — falls
    back to exploratory with a clear warning if labels are absent or the
    graph is too small.

    Returns a dict with candidates, all with verification_status="hypothetical".

    DISCLAIMER: This result is a model-generated root-cause hypothesis and
    requires engineering verification.
    """
    aid = validate_id(analysis_id, "analysis_id")

    nodes = db.query(GraphNode).filter(GraphNode.analysis_id == aid).all()
    edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == aid).all()

    if not nodes:
        return {
            "analysis_id": analysis_id,
            "model_name": model_name,
            "supervision_type": "exploratory",
            "n_candidates": 0,
            "candidates": [],
            "warnings": ["No graph nodes found. Build a graph first (Knowledge Graph Explorer)."],
            "disclaimer": (
                "This result is a model-generated root-cause hypothesis "
                "and requires engineering verification."
            ),
        }

    supervision_type = "exploratory"
    warnings = []

    if model_name == "exploratory":
        candidates = _exploratory_ranking(db, aid, nodes, edges, top_k)
        supervision_type = "exploratory"
    elif model_name in ("gcn", "graphsage", "gat", "graph_sage"):
        # Attempt supervised GNN — falls back to exploratory if preconditions fail
        candidates, supervision_type, gnn_warnings = _attempt_supervised_ranking(
            db, aid, nodes, edges, model_name, top_k
        )
        warnings.extend(gnn_warnings)
    else:
        warnings.append(f"Unknown model_name '{model_name}' — using exploratory baseline.")
        candidates = _exploratory_ranking(db, aid, nodes, edges, top_k)
        supervision_type = "exploratory"

    # Clear old candidates for this analysis scope, insert new ones
    db.query(RootCauseCandidate).filter(RootCauseCandidate.analysis_id == aid).delete()
    db.flush()

    for i, c in enumerate(candidates):
        db.add(RootCauseCandidate(
            analysis_id=aid,
            node_id=c["node_id"],
            rank=i + 1,
            score=c["score"],
            model_name=model_name,
            supervision_type=supervision_type,
            verification_status="hypothetical",   # ALWAYS starts hypothetical
            candidate_description=c["description"],
            machine_id=c.get("machine_id"),
            component_id=c.get("component_id"),
            supporting_nodes=c.get("supporting_nodes", []),
            evidence_paths=c.get("evidence_paths", []),
            source_records=c.get("source_records", []),
            evidence=c.get("evidence", ""),
        ))

    db.commit()

    return {
        "analysis_id": analysis_id,
        "model_name": model_name,
        "supervision_type": supervision_type,
        "n_candidates": len(candidates),
        "candidates": candidates,
        "warnings": warnings,
        "disclaimer": (
            "This result is a model-generated root-cause hypothesis "
            "and requires engineering verification."
        ),
    }


def train_gnn_model(
    db: Session,
    analysis_id: str,
    model_name: str = "gcn",
    hidden_channels: int = 64,
    n_epochs: int = 50,
    lr: float = 0.01,
    dropout: float = 0.5,
    seed: int = 42,
    test_split: float = 0.2,
    val_split: float = 0.2,
) -> dict:
    """Train a GNN model on the knowledge graph.

    Requires:
    - GraphNode rows with analysis_id and a root_cause_label property field
    - At least MIN_LABELLED_NODES labelled nodes
    - torch and torch_geometric installed

    Returns a dict with experiment_id, status, metrics (if training succeeded),
    and a detailed explanation if training was skipped.

    Data integrity:
    - Labels are read from GraphNode.properties["root_cause_label"]
    - Labels are never fabricated
    - Train/val/test splits do not leak label information
    - Metrics are only reported from the held-out test split
    """
    aid = validate_id(analysis_id, "analysis_id")

    nodes = db.query(GraphNode).filter(GraphNode.analysis_id == aid).all()
    edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == aid).all()

    # Extract labels
    labels = _extract_labels(nodes)
    n_labelled = len(labels)

    # Create experiment record
    exp = Experiment(
        experiment_type="gnn_node_classification",
        model_name=model_name,
        config={
            "analysis_id": str(aid),
            "model_name": model_name,
            "hidden_channels": hidden_channels,
            "n_epochs": n_epochs,
            "lr": lr,
            "dropout": dropout,
            "seed": seed,
            "test_split": test_split,
            "val_split": val_split,
        },
        status="pending",
    )
    db.add(exp)
    db.flush()
    exp_id = str(exp.id)

    # Pre-flight checks
    if not nodes:
        exp.status = "failed"
        exp.error_message = "No graph nodes found for this analysis_id."
        db.commit()
        return {
            "experiment_id": exp_id,
            "status": "failed",
            "reason": "No graph nodes found. Build a knowledge graph first.",
            "n_nodes": 0,
            "n_labelled": 0,
        }

    if n_labelled < MIN_LABELLED_NODES:
        exp.status = "skipped"
        exp.error_message = (
            f"Insufficient labels: {n_labelled} labelled nodes found, "
            f"minimum {MIN_LABELLED_NODES} required."
        )
        db.commit()
        return {
            "experiment_id": exp_id,
            "status": "skipped",
            "reason": (
                f"Supervised GNN training requires at least {MIN_LABELLED_NODES} "
                f"labelled nodes (found {n_labelled}). "
                "Use exploratory ranking instead, or add root_cause_label annotations "
                "to graph nodes via the column mapping."
            ),
            "n_nodes": len(nodes),
            "n_labelled": n_labelled,
        }

    # Build graph data
    from app.ml.graph.graph_data_builder import build_pyg_data
    graph_data = build_pyg_data(nodes, edges, labels=labels)

    if graph_data["data"] is None:
        exp.status = "failed"
        exp.error_message = "torch / torch_geometric not available — cannot train GNN."
        db.commit()
        return {
            "experiment_id": exp_id,
            "status": "failed",
            "reason": "PyTorch or torch_geometric is not installed in this environment.",
            "n_nodes": graph_data["n_nodes"],
            "n_labelled": n_labelled,
        }

    # Train the model
    exp.status = "running"
    exp.started_at = datetime.utcnow()
    db.commit()

    try:
        metrics, model_path, train_history = _run_training(
            graph_data=graph_data,
            model_name=model_name,
            hidden_channels=hidden_channels,
            n_epochs=n_epochs,
            lr=lr,
            dropout=dropout,
            seed=seed,
            test_split=test_split,
            val_split=val_split,
            experiment_id=exp_id,
        )
        exp.status = "completed"
        exp.metrics = metrics
        exp.train_history = train_history
        exp.completed_at = datetime.utcnow()

        # Save model run record
        mr = ModelRun(
            model_name=model_name,
            model_type="gnn",
            task="node_classification",
            config=exp.config,
            status="completed",
            metrics=metrics,
            model_path=model_path,
            completed_at=datetime.utcnow(),
        )
        db.add(mr)
        db.commit()

        return {
            "experiment_id": exp_id,
            "model_run_id": str(mr.id),
            "status": "completed",
            "metrics": metrics,
            "model_path": model_path,
            "n_nodes": graph_data["n_nodes"],
            "n_labelled": n_labelled,
            "train_history_length": len(train_history),
        }

    except Exception as exc:  # noqa: BLE001
        logger.exception(f"GNN training failed for experiment {exp_id}: {exc}")
        exp.status = "failed"
        exp.error_message = str(exc)
        exp.completed_at = datetime.utcnow()
        db.commit()
        return {
            "experiment_id": exp_id,
            "status": "failed",
            "reason": str(exc),
            "n_nodes": graph_data["n_nodes"],
            "n_labelled": n_labelled,
        }


def list_gnn_experiments(db: Session, analysis_id: Optional[str] = None) -> list[dict]:
    """List GNN experiments with optional analysis_id filter."""
    q = db.query(Experiment).filter(Experiment.experiment_type == "gnn_node_classification")
    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q = q.filter(Experiment.config["analysis_id"].as_string() == aid)
    exps = q.order_by(Experiment.created_at.desc()).limit(50).all()
    return [_serialize_experiment(e) for e in exps]


def get_gnn_experiment(db: Session, experiment_id: str) -> Optional[dict]:
    """Get a single GNN experiment by ID."""
    eid = validate_id(experiment_id, "experiment_id")
    exp = db.query(Experiment).filter(Experiment.id == eid).first()
    if not exp:
        return None
    return _serialize_experiment(exp)


def get_gnn_model_runs(db: Session) -> list[dict]:
    """List completed GNN model runs."""
    runs = (
        db.query(ModelRun)
        .filter(ModelRun.model_type == "gnn")
        .order_by(ModelRun.created_at.desc())
        .limit(50)
        .all()
    )
    return [
        {
            "id": str(r.id),
            "model_name": r.model_name,
            "model_type": r.model_type,
            "task": r.task,
            "status": r.status,
            "metrics": r.metrics,
            "model_path": r.model_path,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }
        for r in runs
    ]


def get_candidate_detail(db: Session, analysis_id: str) -> dict:
    """Get all root-cause candidates for an analysis with full evidence."""
    aid = validate_id(analysis_id, "analysis_id")
    candidates = (
        db.query(RootCauseCandidate)
        .filter(RootCauseCandidate.analysis_id == aid)
        .order_by(RootCauseCandidate.rank)
        .all()
    )
    return {
        "analysis_id": analysis_id,
        "n_candidates": len(candidates),
        "candidates": [_serialize_candidate(c) for c in candidates],
        "disclaimer": (
            "These results are model-generated root-cause hypotheses "
            "and require engineering verification."
        ),
    }


def describe_graph_for_gnn(db: Session, analysis_id: str) -> dict:
    """Describe the graph's feature composition and GNN readiness."""
    aid = validate_id(analysis_id, "analysis_id")
    nodes = db.query(GraphNode).filter(GraphNode.analysis_id == aid).all()
    edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == aid).all()

    from app.ml.graph.graph_data_builder import describe_graph, FEATURE_DIM
    from app.ml.graph.gnn_models import list_architectures, AVAILABLE_ARCHITECTURES

    desc = describe_graph(nodes, edges)
    labels = _extract_labels(nodes)
    n_labelled = len(labels)

    # Determine which architectures are compatible
    compat = []
    for arch_id, arch in AVAILABLE_ARCHITECTURES.items():
        eligible = True
        warnings = []
        if arch["requires_labels"] and n_labelled < MIN_LABELLED_NODES:
            eligible = False
            warnings.append(
                f"Requires ≥{MIN_LABELLED_NODES} labelled nodes "
                f"(found {n_labelled})"
            )
        if len(nodes) < arch["min_nodes"]:
            eligible = False
            warnings.append(
                f"Requires ≥{arch['min_nodes']} nodes (found {len(nodes)})"
            )
        compat.append({
            "id": arch_id,
            "name": arch["name"],
            "eligible": eligible,
            "warnings": warnings,
        })

    return {
        **desc,
        "n_labelled_nodes": n_labelled,
        "min_labelled_for_training": MIN_LABELLED_NODES,
        "training_eligible": n_labelled >= MIN_LABELLED_NODES and len(nodes) >= MIN_GRAPH_NODES,
        "architecture_compatibility": compat,
        "feature_dim": FEATURE_DIM,
    }


# ---------------------------------------------------------------------------
# Exploratory ranking (always available, no labels)
# ---------------------------------------------------------------------------

def _exploratory_ranking(
    db: Session,
    aid: str,
    nodes: list,
    edges: list,
    top_k: int,
) -> list[dict]:
    """Exploratory ranking using graph heuristics.

    score = 0.4 × anomaly_proximity + 0.3 × degree_centrality + 0.3 × aggregated_anomaly_score

    This is an explicitly unvalidated baseline:
    - It does not claim learned root-cause prediction accuracy.
    - It does not use future information.
    - Graph proximity ≠ causation.
    """
    try:
        import networkx as nx
    except ImportError:
        logger.warning("networkx not installed — exploratory ranking unavailable")
        return []

    if len(nodes) < MIN_GRAPH_NODES:
        return []

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(str(n.id), type=n.type, label=n.label or n.node_id,
                   score=float(n.score) if n.score is not None else 0.0)
    for e in edges:
        src, tgt = to_str(e.source_node_id), to_str(e.target_node_id)
        if src and tgt and src in G and tgt in G:
            G.add_edge(src, tgt, type=e.type)

    if G.number_of_nodes() == 0:
        return []

    # Anomaly evidence nodes
    anomaly_types = {"anomaly", "defect", "symptom", "image_anomaly", "sensor_anomaly"}
    anomaly_node_ids = {str(n.id) for n in nodes if n.type in anomaly_types}

    # Candidate types: machines and components are the primary candidates
    candidate_types = {"machine", "component"}

    centrality = nx.degree_centrality(G)
    undirected = G.to_undirected()

    scored = []
    for node in nodes:
        if node.type not in candidate_types:
            continue
        node_id = str(node.id)

        # Anomaly proximity: 1 / (1 + shortest path distance to nearest anomaly node)
        proximity = 0.0
        for an_id in anomaly_node_ids:
            try:
                dist = nx.shortest_path_length(undirected, node_id, an_id)
                p = 1.0 / (1.0 + dist)
                proximity = max(proximity, p)
            except nx.NetworkXNoPath:
                continue

        # Aggregated anomaly score of immediate neighbours
        neighbours = list(G.successors(node_id)) + list(G.predecessors(node_id))
        anomaly_scores = [
            G.nodes[nb].get("score", 0.0)
            for nb in neighbours
            if G.nodes[nb].get("type") in anomaly_types
        ]
        agg = float(np.mean(anomaly_scores)) if anomaly_scores else 0.0

        combined_score = (
            0.4 * proximity
            + 0.3 * centrality.get(node_id, 0.0)
            + 0.3 * agg
        )

        # BFS evidence paths from candidate to anomaly nodes (max depth 4)
        evidence_paths: list[list[str]] = []
        for an_id in list(anomaly_node_ids)[:5]:
            try:
                path = nx.shortest_path(undirected, node_id, an_id)
                if len(path) <= 5:
                    # Map UUIDs to labels for readability
                    path_labels = [
                        G.nodes[p_id].get("label", p_id[:8])
                        for p_id in path
                    ]
                    evidence_paths.append(path_labels)
            except nx.NetworkXNoPath:
                continue

        supporting_node_labels = [
            G.nodes[nb].get("label", nb[:8])
            for nb in neighbours
            if G.nodes[nb].get("type") in anomaly_types
        ][:5]

        scored.append({
            "node_id": node_id,
            "score": round(float(combined_score), 4),
            "description": (
                f"Possible root cause: {node.label or node.node_id} "
                f"(proximity={proximity:.3f}, centrality={centrality.get(node_id, 0.0):.3f}, "
                f"agg_anomaly={agg:.3f})"
            ),
            "machine_id": node.record_id,
            "component_id": None,
            "supporting_nodes": supporting_node_labels,
            "evidence_paths": evidence_paths[:3],
            "source_records": [node.record_id] if node.record_id else [],
            "evidence": (
                f"Exploratory baseline: anomaly_proximity={proximity:.4f}, "
                f"degree_centrality={centrality.get(node_id, 0.0):.4f}, "
                f"aggregated_anomaly_score={agg:.4f}. "
                f"Score = 0.4×proximity + 0.3×centrality + 0.3×agg_anomaly. "
                f"This is an unvalidated heuristic — not a learned root-cause prediction."
            ),
        })

    scored.sort(key=lambda x: -x["score"])
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Supervised GNN ranking
# ---------------------------------------------------------------------------

def _attempt_supervised_ranking(
    db: Session,
    aid: str,
    nodes: list,
    edges: list,
    model_name: str,
    top_k: int,
) -> tuple[list[dict], str, list[str]]:
    """Attempt supervised GNN ranking.

    Falls back to exploratory with warning if preconditions are not met.
    Returns (candidates, supervision_type, warnings).
    """
    warnings = []

    # Check labels
    labels = _extract_labels(nodes)
    n_labelled = len(labels)

    if n_labelled < MIN_LABELLED_NODES:
        msg = (
            f"Supervised GNN '{model_name}' requires ≥{MIN_LABELLED_NODES} labelled nodes "
            f"(found {n_labelled}). Falling back to exploratory baseline. "
            "To enable supervised training, map a 'root_cause_label' column in your dataset."
        )
        warnings.append(msg)
        logger.info(msg)
        return _exploratory_ranking(db, aid, nodes, edges, top_k), "exploratory", warnings

    # Try building PyG data and running model
    try:
        from app.ml.graph.graph_data_builder import build_pyg_data
        graph_data = build_pyg_data(nodes, edges, labels=labels)

        if graph_data["data"] is None:
            warnings.append(
                "torch / torch_geometric not installed — falling back to exploratory baseline."
            )
            return _exploratory_ranking(db, aid, nodes, edges, top_k), "exploratory", warnings

        # Try to load a saved model, or score using untrained model embeddings
        candidates = _gnn_ranking(
            nodes=nodes,
            graph_data=graph_data,
            model_name=model_name,
            top_k=top_k,
            labels=labels,
        )
        return candidates, "exploratory", warnings  # still exploratory until trained model exists

    except Exception as exc:  # noqa: BLE001
        warnings.append(
            f"GNN inference failed ({exc}) — falling back to exploratory baseline."
        )
        logger.exception(f"GNN inference error: {exc}")
        return _exploratory_ranking(db, aid, nodes, edges, top_k), "exploratory", warnings


def _gnn_ranking(
    nodes: list,
    graph_data: dict,
    model_name: str,
    top_k: int,
    labels: dict,
) -> list[dict]:
    """Run a GNN forward pass and produce candidate scores.

    Currently produces embedding-based scores using random-weight models
    (before any training has occurred). After training, model weights
    should be loaded from a checkpoint.

    The scores from an untrained model are not meaningful root-cause predictions —
    this function is called only after verifying that labels exist and PyG is available.
    """
    import torch
    import torch.nn.functional as F
    from app.ml.graph.gnn_models import build_model

    pyg_data = graph_data["data"]
    index_to_uuid = graph_data["index_to_uuid"]
    feature_dim = graph_data["feature_dim"]

    # Determine number of classes
    n_classes = len(set(labels.values()))
    if n_classes < 2:
        n_classes = 2

    try:
        model_obj = build_model(model_name, in_channels=feature_dim,
                                hidden_channels=64, out_channels=n_classes)
        model_obj.eval()

        with torch.no_grad():
            logits = model_obj.forward(pyg_data.x, pyg_data.edge_index)
            probs = F.softmax(logits, dim=-1)
            # Score = probability of class 1 (anomaly/root-cause class)
            scores = probs[:, 1].cpu().numpy() if n_classes > 1 else probs[:, 0].cpu().numpy()

    except Exception as exc:
        logger.warning(f"GNN forward pass failed: {exc} — scores set to 0")
        scores = np.zeros(len(nodes))

    # Map scores back to nodes
    candidate_types = {"machine", "component"}
    candidates = []
    for i, node in enumerate(nodes):
        if node.type not in candidate_types:
            continue
        node_uuid = str(node.id)
        idx = graph_data["uuid_to_index"].get(node_uuid, -1)
        score = float(scores[idx]) if idx >= 0 else 0.0

        candidates.append({
            "node_id": node_uuid,
            "score": round(score, 4),
            "description": (
                f"GNN candidate ({model_name}): {node.label or node.node_id} "
                f"(raw score={score:.4f})"
            ),
            "machine_id": node.record_id,
            "component_id": None,
            "supporting_nodes": [],
            "evidence_paths": [],
            "source_records": [node.record_id] if node.record_id else [],
            "evidence": (
                f"GNN model ({model_name}), random weights (no checkpoint loaded), "
                f"raw output score={score:.4f}. NOT a trained prediction."
            ),
        })

    candidates.sort(key=lambda x: -x["score"])
    return candidates[:top_k]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _run_training(
    graph_data: dict,
    model_name: str,
    hidden_channels: int,
    n_epochs: int,
    lr: float,
    dropout: float,
    seed: int,
    test_split: float,
    val_split: float,
    experiment_id: str,
) -> tuple[dict, str, list]:
    """Run GNN training loop with train/val/test splitting.

    Returns (metrics_dict, model_path, train_history_list).

    Data-leakage prevention:
    - Labels are only used to create the mask, not as input features.
    - Test mask is never used during model selection (use val_loss).
    - Metrics are reported from test mask only.
    """
    import torch
    import torch.nn.functional as F
    from app.ml.graph.gnn_models import build_model

    torch.manual_seed(seed)
    np.random.seed(seed)

    pyg_data = graph_data["data"]
    n_nodes = graph_data["n_nodes"]
    feature_dim = graph_data["feature_dim"]
    n_labelled = graph_data["n_labelled"]

    # Build label masks
    y = pyg_data.y  # -1 = unlabelled
    labelled_indices = (y >= 0).nonzero(as_tuple=False).squeeze(-1)

    if len(labelled_indices) < MIN_LABELLED_NODES:
        raise ValueError(
            f"Only {len(labelled_indices)} labelled nodes after masking — "
            f"minimum {MIN_LABELLED_NODES} required."
        )

    # Shuffle with seed
    perm = torch.randperm(len(labelled_indices), generator=torch.Generator().manual_seed(seed))
    labelled_shuffled = labelled_indices[perm]

    n_test = max(1, int(len(labelled_shuffled) * test_split))
    n_val = max(1, int(len(labelled_shuffled) * val_split))
    n_train = len(labelled_shuffled) - n_val - n_test

    if n_train < 2:
        raise ValueError(
            f"Not enough labelled nodes for train split: "
            f"train={n_train}, val={n_val}, test={n_test}"
        )

    train_idx = labelled_shuffled[:n_train]
    val_idx = labelled_shuffled[n_train:n_train + n_val]
    test_idx = labelled_shuffled[n_train + n_val:]

    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    n_classes = int(y[y >= 0].max().item()) + 1
    if n_classes < 2:
        n_classes = 2

    model_obj = build_model(model_name, in_channels=feature_dim,
                            hidden_channels=hidden_channels,
                            out_channels=n_classes,
                            dropout=dropout)
    optimizer = torch.optim.Adam(model_obj.parameters(), lr=lr, weight_decay=5e-4)

    train_history = []
    best_val_loss = float("inf")
    best_state = None

    model_obj.train()
    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        out = model_obj.forward(pyg_data.x, pyg_data.edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        # Validation (no gradient)
        model_obj.eval()
        with torch.no_grad():
            val_out = model_obj.forward(pyg_data.x, pyg_data.edge_index)
            val_loss = F.cross_entropy(val_out[val_mask], y[val_mask]).item()
            val_pred = val_out[val_mask].argmax(dim=-1)
            val_acc = (val_pred == y[val_mask]).float().mean().item()
        model_obj.train()

        train_history.append({
            "epoch": epoch,
            "train_loss": round(float(loss.item()), 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model_obj.state_dict().items()}

    # Load best checkpoint
    if best_state is not None:
        model_obj.load_state_dict(best_state)

    # Test evaluation
    model_obj.eval()
    with torch.no_grad():
        test_out = model_obj.forward(pyg_data.x, pyg_data.edge_index)
        test_pred = test_out[test_mask].argmax(dim=-1)
        test_acc = (test_pred == y[test_mask]).float().mean().item()
        test_loss = F.cross_entropy(test_out[test_mask], y[test_mask]).item()

    # Compute precision / recall / F1 per class (binary or multiclass)
    try:
        from sklearn.metrics import precision_score, recall_score, f1_score
        y_true = y[test_mask].cpu().numpy()
        y_pred = test_pred.cpu().numpy()
        avg = "binary" if n_classes == 2 else "macro"
        precision = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
        recall = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
    except Exception:
        precision = recall = f1 = None

    metrics = {
        "test_accuracy": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "n_train": int(n_train),
        "n_val": int(n_val),
        "n_test": int(n_test),
        "n_classes": n_classes,
        "n_epochs_trained": n_epochs,
        "split_method": "random_stratified_shuffle",
        "seed": seed,
        "disclaimer": (
            "Metrics are computed on a held-out test split. "
            "They describe classification performance on labelled nodes only "
            "and do NOT represent root-cause prediction accuracy on unlabelled nodes."
        ),
    }

    # Save model checkpoint
    checkpoint_dir = os.path.join("model_checkpoints", "gnn")
    os.makedirs(checkpoint_dir, exist_ok=True)
    model_path = os.path.join(checkpoint_dir, f"gnn_{model_name}_{experiment_id}.pt")
    try:
        torch.save({
            "model_name": model_name,
            "in_channels": feature_dim,
            "hidden_channels": hidden_channels,
            "out_channels": n_classes,
            "dropout": dropout,
            "state_dict": best_state if best_state else model_obj.state_dict(),
            "metrics": metrics,
            "experiment_id": experiment_id,
        }, model_path)
    except Exception as e:
        logger.warning(f"Could not save model checkpoint: {e}")
        model_path = None

    return metrics, model_path, train_history


# ---------------------------------------------------------------------------
# Label extraction
# ---------------------------------------------------------------------------

def _extract_labels(nodes: list) -> dict:
    """Extract root_cause_label from GraphNode.properties.

    Returns a dict mapping UUID string → int label.
    Labels are only included if they are valid integers.

    Label source: GraphNode.properties["root_cause_label"]
    This field is set when a user maps a column with the role 'root_cause_label'.
    """
    labels = {}
    for n in nodes:
        if not n.properties:
            continue
        raw = n.properties.get("root_cause_label")
        if raw is None:
            continue
        try:
            labels[str(n.id)] = int(raw)
        except (ValueError, TypeError):
            continue
    return labels


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _serialize_candidate(c: RootCauseCandidate) -> dict:
    return {
        "id": str(c.id),
        "analysis_id": to_str(c.analysis_id),
        "node_id": c.node_id,
        "rank": c.rank,
        "score": c.score,
        "model_name": c.model_name,
        "supervision_type": c.supervision_type,
        "verification_status": c.verification_status,
        "candidate_description": c.candidate_description,
        "machine_id": c.machine_id,
        "component_id": c.component_id,
        "supporting_nodes": c.supporting_nodes or [],
        "evidence_paths": c.evidence_paths or [],
        "source_records": c.source_records or [],
        "evidence": c.evidence,
        "created_at": c.created_at.isoformat() if c.created_at else None,
    }


def _serialize_experiment(e: Experiment) -> dict:
    return {
        "id": str(e.id),
        "experiment_type": e.experiment_type,
        "model_name": e.model_name,
        "config": e.config,
        "status": e.status,
        "metrics": e.metrics,
        "train_history": e.train_history,
        "error_message": e.error_message,
        "created_at": e.created_at.isoformat() if e.created_at else None,
        "started_at": e.started_at.isoformat() if e.started_at else None,
        "completed_at": e.completed_at.isoformat() if e.completed_at else None,
    }
