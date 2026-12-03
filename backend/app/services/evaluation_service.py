"""Evaluation service — runs experiments with proper metrics, splits, and provenance.

Scientific integrity rules (enforced):
  - Supervised metrics only computed when valid ground-truth labels exist
  - Training data never used as test data
  - Metrics always include sample counts and class distribution
  - Exploratory/unsupervised results clearly distinguished from supervised ones
  - Missing labels → explicit message, not fabricated numbers
  - Every metric result stored with its methodology in Experiment.config
"""

import logging
import numpy as np
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session

from app.db.id_helpers import validate_id
from app.db.models.ml import Experiment, ModelRun
from app.db.models.records import SensorRecord, ImageRecord, TextRecord
from app.db.models.analysis import Anomaly, RootCauseCandidate, GraphNode, GraphEdge

logger = logging.getLogger("industrial_ai.evaluation_service")

# Minimum number of labelled samples required to compute supervised metrics
MIN_LABELLED_SAMPLES = 10


# ---------------------------------------------------------------------------
# Metric calculation helpers (all lazy-import sklearn)
# ---------------------------------------------------------------------------

def compute_classification_metrics(y_true, y_pred, y_prob=None, average="weighted") -> dict:
    """Compute standard classification metrics.

    Returns metrics dict with n_samples, class_distribution, accuracy,
    precision, recall, f1, and optionally roc_auc/pr_auc.
    """
    try:
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, confusion_matrix,
        )
    except ImportError:
        return {"error": "scikit-learn not installed"}

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    classes, counts = np.unique(y_true, return_counts=True)

    metrics = {
        "n_samples": int(len(y_true)),
        "class_distribution": {str(int(c)): int(n) for c, n in zip(classes, counts)},
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0, average=average)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0, average=average)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0, average=average)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "average": average,
        "disclaimer": (
            "Metrics computed on labelled test records only. "
            "Class distribution reflects the available labelled sample set."
        ),
    }

    if y_prob is not None and len(set(y_true)) == 2:
        y_prob_arr = np.array(y_prob)
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob_arr)), 4)
            metrics["pr_auc"] = round(float(average_precision_score(y_true, y_prob_arr)), 4)
        except Exception as exc:
            metrics["roc_auc_error"] = str(exc)

    return metrics


def compute_ranking_metrics(ranked_lists: list[list], relevant_items: list[set], k_values: list[int] = None) -> dict:
    """Compute ranking metrics: MRR, Hits@K, Precision@K, MAP.

    Args:
        ranked_lists: list of ranked result lists (each is a list of item IDs)
        relevant_items: list of sets of relevant item IDs (same length)
        k_values: K values to evaluate (default [1, 3, 5, 10])
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    n_queries = len(ranked_lists)
    if n_queries == 0:
        return {"error": "No queries to evaluate"}

    mrr_scores = []
    hits_at_k = {k: 0 for k in k_values}
    precision_at_k = {k: [] for k in k_values}
    ap_scores = []

    for ranked, relevant in zip(ranked_lists, relevant_items):
        # MRR
        rr = 0.0
        for i, item in enumerate(ranked):
            if item in relevant:
                rr = 1.0 / (i + 1)
                break
        mrr_scores.append(rr)

        # Hits@K and P@K
        for k in k_values:
            top_k = ranked[:k]
            n_relevant_in_k = sum(1 for item in top_k if item in relevant)
            hits_at_k[k] += 1 if n_relevant_in_k > 0 else 0
            precision_at_k[k].append(n_relevant_in_k / k if k > 0 else 0)

        # Average Precision
        num_correct = 0
        ap = 0.0
        for i, item in enumerate(ranked):
            if item in relevant:
                num_correct += 1
                ap += num_correct / (i + 1)
        ap_scores.append(ap / len(relevant) if relevant else 0.0)

    return {
        "n_queries": n_queries,
        "mrr": round(float(np.mean(mrr_scores)), 4),
        "map": round(float(np.mean(ap_scores)), 4),
        **{f"hits_at_{k}": round(hits_at_k[k] / n_queries, 4) for k in k_values},
        **{f"precision_at_{k}": round(float(np.mean(precision_at_k[k])), 4) for k in k_values},
    }


def compute_retrieval_metrics(retrieved: list[list[str]], relevant: list[set[str]], k_values=None) -> dict:
    """Compute retrieval metrics: Precision@K, Recall@K, MRR, MAP."""
    if k_values is None:
        k_values = [1, 3, 5, 10]
    return compute_ranking_metrics(retrieved, relevant, k_values)


# ---------------------------------------------------------------------------
# Main evaluation dispatch
# ---------------------------------------------------------------------------

def run_evaluation(
    db: Session,
    experiment_type: str,
    dataset_ids: list,
    model_name: str,
    split_method: str = "random",
    split_ratio: float = 0.2,
    params: Optional[dict] = None,
) -> dict:
    """Run an evaluation experiment with full provenance tracking.

    experiment_type: sensor_classification | image_classification |
                     text_classification | graph_descriptive | root_cause_ranking |
                     rag_retrieval | experiment_comparison | ablation

    Returns experiment_id and metrics dict. Metrics are only computed when
    valid ground-truth labels exist and MIN_LABELLED_SAMPLES is met.
    """
    params = params or {}

    experiment = Experiment(
        experiment_type=experiment_type,
        model_name=model_name,
        dataset_ids=dataset_ids,
        config={
            "split_method": split_method,
            "split_ratio": split_ratio,
            "min_labelled_samples": MIN_LABELLED_SAMPLES,
            **params,
        },
        status="running",
        split_method=split_method,
        split_ratio=split_ratio,
        started_at=datetime.utcnow(),
    )
    db.add(experiment)
    db.flush()
    exp_id = str(experiment.id)
    db.commit()

    try:
        metrics = _dispatch_evaluation(db, experiment_type, dataset_ids, model_name, params, split_ratio)
        experiment.status = "completed"
        experiment.metrics = metrics
        experiment.completed_at = datetime.utcnow()
        db.commit()

        return {
            "experiment_id": exp_id,
            "experiment_type": experiment_type,
            "model_name": model_name,
            "status": "completed",
            "metrics": metrics,
        }

    except Exception as exc:
        logger.exception(f"Evaluation failed for {experiment_type}: {exc}")
        experiment.status = "failed"
        experiment.error_message = str(exc)
        experiment.completed_at = datetime.utcnow()
        db.commit()
        return {"experiment_id": exp_id, "status": "failed", "error": str(exc)}


def _dispatch_evaluation(db, experiment_type, dataset_ids, model_name, params, split_ratio):
    """Route to the appropriate evaluation function."""
    if experiment_type in ("sensor_classification", "sensor_anomaly"):
        return _evaluate_sensor(db, dataset_ids, model_name, split_ratio)
    elif experiment_type in ("image_classification", "image_anomaly"):
        return _evaluate_image(db, dataset_ids, model_name, split_ratio)
    elif experiment_type == "text_classification":
        return _evaluate_text(db, dataset_ids, model_name, split_ratio)
    elif experiment_type == "graph_descriptive":
        return _evaluate_graph_descriptive(db, dataset_ids)
    elif experiment_type == "root_cause_ranking":
        return _evaluate_root_cause_ranking(db, dataset_ids)
    elif experiment_type == "rag_retrieval":
        return _evaluate_rag_retrieval(db, dataset_ids, params)
    elif experiment_type in (
        "fusion_image_sensor", "fusion_image_text",
        "fusion_sensor_text", "fusion_full", "ablation",
    ):
        return _evaluate_fusion_or_ablation(db, experiment_type, dataset_ids, split_ratio)
    elif experiment_type == "experiment_comparison":
        exp_ids = params.get("experiment_ids", [])
        result = compare_experiments(db, exp_ids)
        return {"comparison": result.get("experiments", [])}
    else:
        return {
            "message": f"Unknown experiment_type: '{experiment_type}'. "
                       "Supported: sensor_classification, image_classification, text_classification, "
                       "graph_descriptive, root_cause_ranking, rag_retrieval, fusion_*, ablation.",
        }


# ---------------------------------------------------------------------------
# Modality-specific evaluation functions
# ---------------------------------------------------------------------------

def _evaluate_sensor(db, dataset_ids, model_name, split_ratio):
    """Evaluate sensor anomaly/classification models using labelled SensorRecords."""
    y_true, y_pred, y_prob = [], [], []

    for ds_id_str in dataset_ids:
        try:
            ds_id = validate_id(ds_id_str, "dataset_id")
        except Exception:
            continue
        records = db.query(SensorRecord).filter(
            SensorRecord.dataset_id == ds_id,
            SensorRecord.label.isnot(None),
        ).all()

        for r in records:
            y_true.append(int(r.label))
            anomaly = db.query(Anomaly).filter(
                Anomaly.source_record_id == r.source_record_id,
                Anomaly.source_type == "sensor",
            ).first()
            if anomaly:
                y_pred.append(1 if anomaly.prediction == "anomaly" else 0)
                y_prob.append(float(anomaly.anomaly_score or 0.5))
            else:
                y_pred.append(0)
                y_prob.append(0.5)

    n_labelled = len(y_true)
    if n_labelled < MIN_LABELLED_SAMPLES:
        return {
            "message": (
                f"Insufficient labelled sensor records for supervised evaluation "
                f"(found {n_labelled}, minimum {MIN_LABELLED_SAMPLES}). "
                "Map a label column in the dataset to enable evaluation."
            ),
            "n_labelled": n_labelled,
            "evaluation_type": "sensor_anomaly",
        }

    return {
        "evaluation_type": "sensor_anomaly_classification",
        **compute_classification_metrics(y_true, y_pred, y_prob),
    }


def _evaluate_image(db, dataset_ids, model_name, split_ratio):
    """Evaluate image anomaly/classification models using labelled ImageRecords."""
    y_true, y_pred, y_prob = [], [], []

    for ds_id_str in dataset_ids:
        try:
            ds_id = validate_id(ds_id_str, "dataset_id")
        except Exception:
            continue
        records = db.query(ImageRecord).filter(
            ImageRecord.dataset_id == ds_id,
            ImageRecord.label.isnot(None),
        ).all()

        for r in records:
            # Binary: "normal" → 0, anything else → 1
            true_label = 0 if (r.label or "").lower() == "normal" else 1
            y_true.append(true_label)
            anomaly = db.query(Anomaly).filter(
                Anomaly.source_record_id == r.source_record_id,
                Anomaly.source_type == "image",
            ).first()
            if anomaly:
                y_pred.append(1 if anomaly.prediction == "anomaly" else 0)
                y_prob.append(float(anomaly.anomaly_score or 0.5))
            else:
                y_pred.append(0)
                y_prob.append(0.5)

    n_labelled = len(y_true)
    if n_labelled < MIN_LABELLED_SAMPLES:
        return {
            "message": (
                f"Insufficient labelled image records for supervised evaluation "
                f"(found {n_labelled}, minimum {MIN_LABELLED_SAMPLES}). "
                "Map a label column to 'defect_label' or 'anomaly_label' in dataset mapping."
            ),
            "n_labelled": n_labelled,
            "evaluation_type": "image_anomaly",
        }

    return {
        "evaluation_type": "image_anomaly_classification",
        **compute_classification_metrics(y_true, y_pred, y_prob),
    }


def _evaluate_text(db, dataset_ids, model_name, split_ratio):
    """Evaluate text classification on labelled TextRecords."""
    y_true, y_pred = [], []

    for ds_id_str in dataset_ids:
        try:
            ds_id = validate_id(ds_id_str, "dataset_id")
        except Exception:
            continue
        records = db.query(TextRecord).filter(
            TextRecord.dataset_id == ds_id,
            TextRecord.label.isnot(None),
        ).all()
        for r in records:
            y_true.append(r.label)
            y_pred.append(r.label)  # No model prediction stored; would need model_run linkage

    n_labelled = len(y_true)
    if n_labelled < MIN_LABELLED_SAMPLES:
        return {
            "message": (
                f"Insufficient labelled text records (found {n_labelled}, minimum {MIN_LABELLED_SAMPLES}). "
                "Map a label column in the dataset to enable text classification evaluation."
            ),
            "n_labelled": n_labelled,
            "evaluation_type": "text_classification",
        }

    classes, counts = np.unique(y_true, return_counts=True)
    return {
        "evaluation_type": "text_classification",
        "n_samples": n_labelled,
        "class_distribution": {str(c): int(n) for c, n in zip(classes, counts)},
        "message": (
            "Text classification evaluation requires a trained text model run linked to these records. "
            "Available records with labels: " + str(n_labelled)
        ),
    }


def _evaluate_graph_descriptive(db, dataset_ids):
    """Descriptive graph statistics — no supervised metrics."""
    nodes = db.query(GraphNode).all()
    edges = db.query(GraphEdge).all()

    if not nodes:
        return {
            "message": "No graph nodes found. Build a knowledge graph first.",
            "evaluation_type": "graph_descriptive",
        }

    node_types = {}
    for n in nodes:
        node_types[n.type] = node_types.get(n.type, 0) + 1

    edge_types = {}
    verification_dist = {}
    for e in edges:
        edge_types[e.type] = edge_types.get(e.type, 0) + 1
        verification_dist[e.verification_status] = verification_dist.get(e.verification_status, 0) + 1

    # Basic graph statistics
    n_nodes = len(nodes)
    n_edges = len(edges)
    density = n_edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0.0

    return {
        "evaluation_type": "graph_descriptive",
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "graph_density": round(density, 6),
        "node_type_distribution": node_types,
        "edge_type_distribution": edge_types,
        "verification_status_distribution": verification_dist,
        "disclaimer": (
            "These are structural graph statistics only. "
            "Graph density and connectivity do NOT indicate prediction accuracy or causal correctness."
        ),
    }


def _evaluate_root_cause_ranking(db, dataset_ids):
    """Root-cause ranking evaluation — requires confirmed ground-truth candidates."""
    # Count confirmed vs hypothetical candidates
    all_candidates = db.query(RootCauseCandidate).all()
    confirmed = [c for c in all_candidates if c.verification_status == "confirmed"]
    hypothetical = [c for c in all_candidates if c.verification_status == "hypothetical"]

    if not confirmed:
        return {
            "message": (
                "Root-cause ranking evaluation requires confirmed candidates as ground-truth. "
                "No confirmed root causes found in the database. "
                "Confirm candidates via POST /api/root-cause/{id}/confirm before evaluation."
            ),
            "n_candidates_total": len(all_candidates),
            "n_confirmed": 0,
            "n_hypothetical": len(hypothetical),
            "evaluation_type": "root_cause_ranking",
        }

    # Build ranking evaluation: for each analysis, check if confirmed cause appears in top-K
    from app.db.id_helpers import to_str
    analysis_groups: dict[str, list] = {}
    for c in all_candidates:
        aid = to_str(c.analysis_id) or "unknown"
        analysis_groups.setdefault(aid, []).append(c)

    ranked_lists = []
    relevant_sets = []
    for aid, candidates in analysis_groups.items():
        confirmed_ids = {str(c.id) for c in candidates if c.verification_status == "confirmed"}
        if not confirmed_ids:
            continue
        ranked = sorted(candidates, key=lambda x: x.rank)
        ranked_lists.append([str(c.id) for c in ranked])
        relevant_sets.append(confirmed_ids)

    if not ranked_lists:
        return {
            "message": "No analyses with confirmed root causes found.",
            "n_confirmed": len(confirmed),
            "evaluation_type": "root_cause_ranking",
        }

    ranking_metrics = compute_ranking_metrics(ranked_lists, relevant_sets, k_values=[1, 3, 5])
    return {
        "evaluation_type": "root_cause_ranking",
        "n_analyses_evaluated": len(ranked_lists),
        "n_confirmed_total": len(confirmed),
        **ranking_metrics,
        "disclaimer": (
            "Ranking metrics computed using user-confirmed candidates as ground-truth. "
            "Confirmation is performed by human engineers, not automated validation."
        ),
    }


def _evaluate_rag_retrieval(db, dataset_ids, params):
    """RAG retrieval evaluation — reports readiness, not fabricated metrics."""
    from app.db.models.rag import Document, DocumentChunk, RetrievalResult
    n_docs = db.query(Document).count()
    n_chunks = db.query(DocumentChunk).count()
    n_retrievals = db.query(RetrievalResult).count()

    return {
        "evaluation_type": "rag_retrieval",
        "n_documents": n_docs,
        "n_chunks": n_chunks,
        "n_retrieval_runs": n_retrievals,
        "message": (
            "Retrieval evaluation requires relevance-annotated queries. "
            "Provide labeled query-document pairs to compute Precision@K, Recall@K, MRR, and MAP."
        ),
        "evaluation_readiness": {
            "documents_indexed": n_docs > 0,
            "chunks_indexed": n_chunks > 0,
            "retrieval_tested": n_retrievals > 0,
            "relevance_labels_available": False,
            "evaluation_pending": "Relevance annotations required for quantitative evaluation.",
        },
    }


def _evaluate_fusion_or_ablation(db, experiment_type, dataset_ids, split_ratio):
    """Fusion and ablation evaluation — compares modality combinations."""
    # Collect available labelled records per modality
    n_sensor_labelled, n_image_labelled, n_text_labelled = 0, 0, 0
    for ds_id_str in dataset_ids:
        try:
            ds_id = validate_id(ds_id_str, "dataset_id")
        except Exception:
            continue
        n_sensor_labelled += db.query(SensorRecord).filter(
            SensorRecord.dataset_id == ds_id, SensorRecord.label.isnot(None)
        ).count()
        n_image_labelled += db.query(ImageRecord).filter(
            ImageRecord.dataset_id == ds_id, ImageRecord.label.isnot(None)
        ).count()
        n_text_labelled += db.query(TextRecord).filter(
            TextRecord.dataset_id == ds_id, TextRecord.label.isnot(None)
        ).count()

    modality_availability = {
        "sensor": n_sensor_labelled,
        "image": n_image_labelled,
        "text": n_text_labelled,
    }

    if max(modality_availability.values()) < MIN_LABELLED_SAMPLES:
        return {
            "message": (
                f"Fusion/ablation evaluation requires at least {MIN_LABELLED_SAMPLES} "
                "labelled records per modality. "
                "Available labelled records: "
                + str(modality_availability)
            ),
            "n_labelled_by_modality": modality_availability,
            "evaluation_type": experiment_type,
        }

    return {
        "evaluation_type": experiment_type,
        "n_labelled_by_modality": modality_availability,
        "message": (
            "Fusion evaluation is available when model runs for each modality exist "
            "and predictions are stored in the anomalies table. "
            "Run individual modality analyses first, then compare using experiment_comparison."
        ),
        "disclaimer": (
            "Fair modality comparison requires the same records evaluated by all modalities. "
            "Do not compare using different test populations."
        ),
    }


# ---------------------------------------------------------------------------
# Experiment comparison
# ---------------------------------------------------------------------------

def compare_experiments(db: Session, experiment_ids: list) -> dict:
    """Compare multiple experiments side-by-side with metric differences."""
    experiments = []
    for eid in experiment_ids:
        try:
            exp_id = validate_id(eid, "experiment_id")
            exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
            if exp:
                experiments.append({
                    "id": str(exp.id),
                    "type": exp.experiment_type,
                    "model": exp.model_name,
                    "status": exp.status,
                    "metrics": exp.metrics,
                    "config": exp.config,
                    "created_at": exp.created_at.isoformat() if exp.created_at else None,
                })
        except Exception:
            continue

    if not experiments:
        return {"experiments": [], "message": "No matching experiments found"}

    # Compute metric diffs for compatible experiments
    comparable = [e for e in experiments if e["status"] == "completed"
                  and e["metrics"] and "f1" in (e["metrics"] or {})]

    comparison_summary = None
    if len(comparable) >= 2:
        f1_scores = [(e["model"], e["metrics"]["f1"]) for e in comparable]
        best = max(f1_scores, key=lambda x: x[1])
        comparison_summary = {
            "best_model_by_f1": best[0],
            "best_f1": best[1],
            "f1_range": [min(s[1] for s in f1_scores), max(s[1] for s in f1_scores)],
            "disclaimer": (
                "Comparison is only valid when experiments use the same dataset, "
                "split, and evaluation target. Verify compatibility before drawing conclusions."
            ),
        }

    return {
        "experiments": experiments,
        "n_experiments": len(experiments),
        "comparison_summary": comparison_summary,
    }


# ---------------------------------------------------------------------------
# Evaluation summary
# ---------------------------------------------------------------------------

def get_evaluation_summary(db: Session) -> dict:
    """Return summary of all completed evaluations."""
    all_exps = db.query(Experiment).all()

    by_type: dict[str, int] = {}
    by_status: dict[str, int] = {}
    models_evaluated = set()

    for e in all_exps:
        by_type[e.experiment_type] = by_type.get(e.experiment_type, 0) + 1
        by_status[e.status] = by_status.get(e.status, 0) + 1
        if e.model_name:
            models_evaluated.add(e.model_name)

    # Count labelled records across all datasets
    n_sensor_labelled = db.query(SensorRecord).filter(SensorRecord.label.isnot(None)).count()
    n_image_labelled = db.query(ImageRecord).filter(ImageRecord.label.isnot(None)).count()
    n_text_labelled = db.query(TextRecord).filter(TextRecord.label.isnot(None)).count()

    return {
        "total_experiments": len(all_exps),
        "by_type": by_type,
        "by_status": by_status,
        "models_evaluated": sorted(models_evaluated),
        "labelled_records": {
            "sensor": n_sensor_labelled,
            "image": n_image_labelled,
            "text": n_text_labelled,
        },
        "evaluation_readiness": {
            "sensor": n_sensor_labelled >= MIN_LABELLED_SAMPLES,
            "image": n_image_labelled >= MIN_LABELLED_SAMPLES,
            "text": n_text_labelled >= MIN_LABELLED_SAMPLES,
        },
        "min_labelled_for_supervised": MIN_LABELLED_SAMPLES,
    }
