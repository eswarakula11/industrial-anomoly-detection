"""Knowledge graph service — Phase 8.

Builds an evidence-based knowledge graph from all upstream analysis outputs:
  - Image anomaly detection results (Phases 4)
  - Sensor anomaly detection results (Phase 5)
  - Text analysis entities and relations (Phase 6)
  - Multimodal fusion matched groups (Phase 7)

Implements:
  - Full provenance-aware graph construction
  - GraphNode and GraphEdge deduplication
  - Verification status (verified / inferred / hypothetical / confirmed)
  - Graph build run tracking
  - Graph summary and statistics
  - Node detail with neighbour list
  - Node search
  - Path finding
  - Edge review workflow
  - Cytoscape.js serialization
  - NetworkX analytics

Scientific integrity:
  - No node created without traceable source
  - No edge created without documented rule
  - Verification status always set
  - Evidence text always set
  - Graph metrics do NOT imply causation
"""

import logging
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session

from app.db.id_helpers import validate_id, to_str
from app.db.models.records import TextRecord, TextEntity
from app.db.models.analysis import (
    Anomaly, GraphNode, GraphEdge, RootCauseCandidate,
    GraphBuildRun, GraphEdgeReview,
)
from app.db.models.ml import ModelRun
from app.db.models.fusion import FusionResult, MatchedGroup

logger = logging.getLogger("industrial_ai.graph_service")

# ---------------------------------------------------------------------------
# Node type registry (canonical type strings, colours for Cytoscape)
# ---------------------------------------------------------------------------

NODE_TYPE_STYLES = {
    "machine":               {"color": "#3b82f6", "shape": "rectangle"},
    "component":             {"color": "#06b6d4", "shape": "roundrectangle"},
    "sensor":                {"color": "#22c55e", "shape": "ellipse"},
    "image_inspection":      {"color": "#f97316", "shape": "diamond"},
    "image_anomaly":         {"color": "#ef4444", "shape": "triangle"},
    "sensor_observation":    {"color": "#22c55e", "shape": "roundrectangle"},
    "sensor_anomaly":        {"color": "#ef4444", "shape": "triangle"},
    "text_report":           {"color": "#a855f7", "shape": "hexagon"},
    "symptom":               {"color": "#eab308", "shape": "ellipse"},
    "defect":                {"color": "#f97316", "shape": "diamond"},
    "failure_mode":          {"color": "#991b1b", "shape": "triangle"},
    "fault_code":            {"color": "#b91c1c", "shape": "roundrectangle"},
    "maintenance_action":    {"color": "#14b8a6", "shape": "roundrectangle"},
    "root_cause_candidate":  {"color": "#f59e0b", "shape": "star"},
    "technical_document":    {"color": "#6b7280", "shape": "hexagon"},
    "fusion_result":         {"color": "#8b5cf6", "shape": "roundrectangle"},
    # Legacy / fallback
    "anomaly":               {"color": "#ef4444", "shape": "triangle"},
}

RELATIONSHIP_TYPES = [
    "HAS_COMPONENT", "HAS_SENSOR", "INSPECTED_BY", "PRODUCED_IMAGE",
    "DESCRIBED_BY", "HAS_ANOMALY", "SHOWS_DEFECT", "HAS_SYMPTOM",
    "HAS_FAILURE_MODE", "ASSOCIATED_WITH", "POSSIBLE_CAUSE",
    "REQUIRES_INSPECTION", "RESOLVED_BY", "REPLACED_BY",
    "SUPPORTED_BY_DOCUMENT", "CORROBORATED_BY", "OBSERVED_DURING",
    "MATCHED_WITH",
]


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph_from_all_sources(
    db: Session,
    image_analysis_id: Optional[str] = None,
    sensor_analysis_id: Optional[str] = None,
    text_analysis_id: Optional[str] = None,
    fusion_run_id: Optional[str] = None,
    clear_existing: bool = False,
) -> dict:
    """Build the knowledge graph from all available upstream analysis results.

    Combines image anomalies, sensor anomalies, text entities, and fusion
    matched groups into a unified provenance-tracked graph.

    Args:
        image_analysis_id: model_run UUID from image analysis
        sensor_analysis_id: model_run UUID from sensor analysis
        text_analysis_id: model_run UUID from text analysis
        fusion_run_id: fusion_run UUID from multimodal fusion
        clear_existing: if True, delete nodes/edges from these analysis IDs first

    Returns:
        dict with build run ID, counts, warnings, status.
    """
    img_aid = validate_id(image_analysis_id, "image_analysis_id") if image_analysis_id else None
    sen_aid = validate_id(sensor_analysis_id, "sensor_analysis_id") if sensor_analysis_id else None
    txt_aid = validate_id(text_analysis_id, "text_analysis_id") if text_analysis_id else None
    fus_id = validate_id(fusion_run_id, "fusion_run_id") if fusion_run_id else None

    # Create build run record
    brun = GraphBuildRun(
        image_analysis_id=img_aid,
        sensor_analysis_id=sen_aid,
        text_analysis_id=txt_aid,
        fusion_run_id=fus_id,
        status="running",
        config={
            "image_analysis_id": img_aid,
            "sensor_analysis_id": sen_aid,
            "text_analysis_id": txt_aid,
            "fusion_run_id": fus_id,
            "clear_existing": clear_existing,
        },
    )
    db.add(brun)
    db.flush()
    brun_id = str(brun.id)

    warnings = []
    n_created = 0
    n_edges_created = 0
    n_duplicates = 0

    try:
        # Determine a stable "analysis scope" ID (use first available)
        scope_id = img_aid or sen_aid or txt_aid or brun_id

        if clear_existing:
            # Clear nodes/edges associated with the given scope
            for aid in [img_aid, sen_aid, txt_aid]:
                if aid:
                    db.query(GraphEdge).filter(GraphEdge.analysis_id == aid).delete()
                    db.query(GraphNode).filter(GraphNode.analysis_id == aid).delete()
            db.flush()

        # Shared node cache: node_id string → GraphNode
        node_cache: dict[str, GraphNode] = {}

        def _load_existing():
            """Pre-populate cache with any existing nodes to avoid duplicates."""
            existing = db.query(GraphNode).filter(GraphNode.analysis_id == scope_id).all()
            for n in existing:
                node_cache[n.node_id] = n

        _load_existing()

        def upsert_node(
            node_id: str,
            node_type: str,
            label: str,
            record_id: Optional[str] = None,
            source_file: Optional[str] = None,
            source_dataset_id: Optional[str] = None,
            verification: str = "verified",
            evidence: str = "",
            score: Optional[float] = None,
            prediction: Optional[str] = None,
            properties: Optional[dict] = None,
        ) -> GraphNode:
            nonlocal n_created, n_duplicates
            if node_id in node_cache:
                n_duplicates += 1
                return node_cache[node_id]
            node = GraphNode(
                analysis_id=scope_id,
                node_id=node_id,
                type=node_type,
                label=label,
                record_id=record_id,
                source_dataset_id=source_dataset_id,
                source_file=source_file,
                verification_status=verification,
                evidence=evidence if evidence else f"{node_type} from dataset",
                score=score,
                prediction=prediction,
                properties=properties,
            )
            db.add(node)
            db.flush()
            node_cache[node_id] = node
            n_created += 1
            return node

        def add_edge_safe(
            src: GraphNode,
            tgt: GraphNode,
            edge_type: str,
            verification: str = "inferred",
            evidence: str = "",
            provenance: str = "model_prediction",
        ) -> None:
            nonlocal n_edges_created
            # Prevent duplicate edges of the same type between same nodes
            existing = db.query(GraphEdge).filter(
                GraphEdge.analysis_id == scope_id,
                GraphEdge.source_node_id == str(src.id),
                GraphEdge.target_node_id == str(tgt.id),
                GraphEdge.type == edge_type,
            ).first()
            if existing:
                return
            db.add(GraphEdge(
                analysis_id=scope_id,
                source_node_id=str(src.id),
                target_node_id=str(tgt.id),
                type=edge_type,
                verification_status=verification,
                evidence=evidence or f"Edge created by {provenance}",
                provenance=provenance,
            ))
            n_edges_created += 1

        # -------------------------------------------------------------------
        # 1. Image anomaly results
        # -------------------------------------------------------------------
        if img_aid:
            image_anomalies = db.query(Anomaly).filter(
                Anomaly.analysis_id == img_aid,
                Anomaly.source_type == "image",
            ).all()

            if not image_anomalies:
                warnings.append(f"No image anomalies found for analysis {img_aid[:8]}")

            for a in image_anomalies:
                mid = a.machine_id or "UNKNOWN"
                machine_node = upsert_node(
                    f"machine::{mid}", "machine", mid, record_id=mid,
                    source_file=a.source_file, verification="verified",
                    evidence="Machine ID from image dataset mapping",
                )
                insp_node = upsert_node(
                    f"image_inspection::{a.source_record_id}",
                    "image_inspection",
                    f"Image: {a.source_record_id}",
                    record_id=a.source_record_id,
                    source_file=a.source_file, verification="verified",
                    evidence="Image inspection record from dataset",
                )
                add_edge_safe(machine_node, insp_node, "INSPECTED_BY", "verified",
                              "Machine inspected via image dataset", "dataset_mapping")

                anom_node = upsert_node(
                    f"image_anomaly::{str(a.id)}",
                    "image_anomaly",
                    f"Image anomaly: {a.prediction}",
                    record_id=a.source_record_id,
                    source_file=a.source_file, verification="inferred",
                    evidence=f"Detected by {a.model_name}, score={a.anomaly_score:.4f}" if a.anomaly_score else f"Detected by {a.model_name}",
                    score=a.anomaly_score, prediction=a.prediction,
                )
                add_edge_safe(insp_node, anom_node, "HAS_ANOMALY", "inferred",
                              f"{a.model_name} detected anomaly", "model_prediction")

                if a.prediction == "anomaly":
                    defect_node = upsert_node(
                        f"defect::{a.source_record_id}::{img_aid[:8]}",
                        "defect",
                        f"Defect in {a.source_record_id}",
                        record_id=a.source_record_id,
                        source_file=a.source_file, verification="inferred",
                        evidence=f"Image anomaly score={a.anomaly_score:.4f}" if a.anomaly_score else "Image anomaly detected",
                        score=a.anomaly_score,
                    )
                    add_edge_safe(insp_node, defect_node, "SHOWS_DEFECT", "inferred",
                                  f"Score={a.anomaly_score:.4f}" if a.anomaly_score else "Defect detected",
                                  "model_prediction")

        # -------------------------------------------------------------------
        # 2. Sensor anomaly results
        # -------------------------------------------------------------------
        if sen_aid:
            sensor_anomalies = db.query(Anomaly).filter(
                Anomaly.analysis_id == sen_aid,
                Anomaly.source_type == "sensor",
            ).all()

            if not sensor_anomalies:
                warnings.append(f"No sensor anomalies found for analysis {sen_aid[:8]}")

            for a in sensor_anomalies:
                mid = a.machine_id or "UNKNOWN"
                machine_node = upsert_node(
                    f"machine::{mid}", "machine", mid, record_id=mid,
                    source_file=a.source_file, verification="verified",
                    evidence="Machine ID from sensor dataset mapping",
                )
                sensor_node = upsert_node(
                    f"sensor::{a.source_record_id}::{mid}",
                    "sensor",
                    f"Sensor {a.source_record_id}",
                    record_id=a.source_record_id,
                    source_file=a.source_file, verification="verified",
                    evidence="Sensor record from dataset",
                )
                add_edge_safe(machine_node, sensor_node, "HAS_SENSOR", "verified",
                              "Sensor mapped to machine via dataset", "dataset_mapping")

                obs_node = upsert_node(
                    f"sensor_observation::{a.source_record_id}",
                    "sensor_observation",
                    f"Sensor obs {a.source_record_id}",
                    record_id=a.source_record_id,
                    source_file=a.source_file, verification="verified",
                    evidence="Sensor measurement record",
                )
                add_edge_safe(sensor_node, obs_node, "OBSERVED_DURING", "verified",
                              "Sensor reading during observation period", "dataset_mapping")

                if a.prediction == "anomaly":
                    sanom_node = upsert_node(
                        f"sensor_anomaly::{str(a.id)}",
                        "sensor_anomaly",
                        f"Sensor anomaly (score={a.anomaly_score:.3f})" if a.anomaly_score else "Sensor anomaly",
                        record_id=a.source_record_id,
                        source_file=a.source_file, verification="inferred",
                        evidence=f"{a.model_name}: anomaly_score={a.anomaly_score:.4f}" if a.anomaly_score else f"{a.model_name}: anomaly detected",
                        score=a.anomaly_score, prediction=a.prediction,
                    )
                    add_edge_safe(obs_node, sanom_node, "HAS_ANOMALY", "inferred",
                                  f"{a.model_name} anomaly detection", "model_prediction")

        # -------------------------------------------------------------------
        # 3. Text analysis entities
        # -------------------------------------------------------------------
        if txt_aid:
            txt_run = db.query(ModelRun).filter(ModelRun.id == txt_aid).first()
            if not txt_run or not txt_run.dataset_ids:
                warnings.append(f"Text analysis run {txt_aid[:8]} not found or has no dataset")
            else:
                txt_ds_id = txt_run.dataset_ids[0]
                text_records = db.query(TextRecord).filter(
                    TextRecord.dataset_id == txt_ds_id
                ).limit(200).all()

                if not text_records:
                    warnings.append(f"No text records found for dataset {txt_ds_id[:8]}")

                for tr in text_records:
                    machine_node = None
                    if tr.machine_id:
                        machine_node = upsert_node(
                            f"machine::{tr.machine_id}", "machine", tr.machine_id,
                            record_id=tr.machine_id, source_file=tr.source_file,
                            verification="verified",
                            evidence="Machine ID from text dataset mapping",
                        )

                    report_node = upsert_node(
                        f"text_report::{str(tr.id)}",
                        "text_report",
                        f"Report: {tr.source_record_id}",
                        record_id=tr.source_record_id,
                        source_file=tr.source_file, verification="verified",
                        evidence="Text maintenance/fault record from dataset",
                    )
                    if machine_node:
                        add_edge_safe(machine_node, report_node, "DESCRIBED_BY", "verified",
                                      "Text record linked to machine via machine_id", "dataset_mapping")

                    entities = db.query(TextEntity).filter(
                        TextEntity.text_record_id == str(tr.id)
                    ).all()
                    for ent in entities:
                        if ent.entity_type in ("symptom", "fault", "failure_mode", "fault_code"):
                            type_map = {
                                "symptom": "symptom",
                                "fault": "defect",
                                "failure_mode": "failure_mode",
                                "fault_code": "fault_code",
                            }
                            ent_type = type_map.get(ent.entity_type, ent.entity_type)
                            ent_key = f"{ent_type}::{ent.entity_text}::{str(tr.id)}"
                            ent_node = upsert_node(
                                ent_key, ent_type,
                                ent.entity_text,
                                record_id=tr.source_record_id,
                                source_file=tr.source_file, verification="inferred",
                                evidence=f"Extracted by NER ({ent.extraction_method}), confidence={ent.confidence or 0:.2f}",
                            )
                            rel_type = "HAS_SYMPTOM" if ent_type == "symptom" else "HAS_FAILURE_MODE" if ent_type == "failure_mode" else "SHOWS_DEFECT"
                            add_edge_safe(report_node, ent_node, rel_type, "inferred",
                                          f"Entity extracted by NER from text report", "ner")

                        elif ent.entity_type == "maintenance_action":
                            ma_node = upsert_node(
                                f"maintenance_action::{ent.entity_text}::{str(tr.id)}",
                                "maintenance_action",
                                ent.entity_text,
                                record_id=tr.source_record_id,
                                source_file=tr.source_file, verification="inferred",
                                evidence=f"Maintenance action extracted by NER",
                            )
                            add_edge_safe(report_node, ma_node, "RESOLVED_BY", "inferred",
                                          "Maintenance action referenced in text report", "ner")

        # -------------------------------------------------------------------
        # 4. Multimodal fusion matched groups
        # -------------------------------------------------------------------
        if fus_id:
            fusion_results = db.query(FusionResult).filter(
                FusionResult.fusion_run_id == fus_id
            ).all()

            if not fusion_results:
                warnings.append(f"No fusion results found for run {fus_id[:8]}")

            for fr in fusion_results:
                mid = fr.machine_id or "UNKNOWN"
                machine_node = upsert_node(
                    f"machine::{mid}", "machine", mid, record_id=mid,
                    verification="verified",
                    evidence="Machine ID from multimodal fusion",
                )
                fusion_node = upsert_node(
                    f"fusion_result::{str(fr.id)}",
                    "fusion_result",
                    f"Fusion: {fr.combined_assessment[:60] if fr.combined_assessment else mid}",
                    record_id=str(fr.id),
                    verification="inferred",
                    evidence=f"Fusion strategy: {fr.fusion_strategy}. {fr.combined_assessment or ''}",
                    prediction=fr.agreement_status,
                )
                add_edge_safe(machine_node, fusion_node, "ASSOCIATED_WITH", "inferred",
                              f"Multimodal fusion result for {mid}", "fusion")

                # Cross-modal CORROBORATED_BY / MATCHED_WITH edges
                if fr.matched_group_id:
                    grp = db.query(MatchedGroup).filter(
                        MatchedGroup.id == str(fr.matched_group_id)
                    ).first()
                    if grp and grp.image_record_id and grp.sensor_record_id:
                        # Look for existing image_anomaly and sensor_anomaly nodes
                        img_anom_key = f"image_inspection::{str(grp.image_record_id)}"
                        sen_obs_key = f"sensor_observation::{str(grp.sensor_record_id)}"
                        img_node = node_cache.get(img_anom_key)
                        sen_node = node_cache.get(sen_obs_key)
                        if img_node and sen_node:
                            add_edge_safe(img_node, fusion_node, "CORROBORATED_BY", "inferred",
                                          "Cross-modal fusion association", "fusion")
                            add_edge_safe(sen_node, fusion_node, "CORROBORATED_BY", "inferred",
                                          "Cross-modal fusion association", "fusion")

        # -------------------------------------------------------------------
        # 5. Root-cause candidates (from any existing candidates in scope)
        # -------------------------------------------------------------------
        from app.db.models.analysis import RootCauseCandidate
        for aid in [img_aid, sen_aid]:
            if not aid:
                continue
            candidates = db.query(RootCauseCandidate).filter(
                RootCauseCandidate.analysis_id == aid
            ).order_by(RootCauseCandidate.rank).all()

            for c in candidates:
                rc_node = upsert_node(
                    f"root_cause_candidate::{str(c.id)}",
                    "root_cause_candidate",
                    f"RC Rank {c.rank}: {(c.candidate_description or '')[:60]}",
                    record_id=c.node_id,
                    verification=c.verification_status,
                    evidence=c.evidence or f"Ranked by {c.model_name or 'exploratory'}",
                    score=c.score,
                )
                # Link supporting anomaly nodes
                for an_key in (c.supporting_nodes or []):
                    an_node = node_cache.get(f"image_anomaly::{an_key}") or \
                              node_cache.get(f"sensor_anomaly::{an_key}") or \
                              node_cache.get(f"anomaly::{an_key}")
                    if an_node:
                        add_edge_safe(an_node, rc_node, "POSSIBLE_CAUSE", "hypothetical",
                                      f"Score={c.score:.4f}" if c.score else "Exploratory candidate",
                                      "graph_ranking")

        db.commit()

        # Update build run
        brun.status = "completed"
        brun.n_nodes_created = n_created
        brun.n_edges_created = n_edges_created
        brun.n_duplicates_skipped = n_duplicates
        brun.warnings = warnings if warnings else None
        brun.completed_at = datetime.utcnow()
        db.commit()

        # Total counts in this scope
        total_nodes = db.query(GraphNode).filter(GraphNode.analysis_id == scope_id).count()
        total_edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == scope_id).count()

        logger.info(f"Graph built: {n_created} new nodes, {n_edges_created} new edges, {n_duplicates} duplicates skipped")

        return {
            "build_run_id": brun_id,
            "scope_id": scope_id,
            "n_nodes_created": n_created,
            "n_edges_created": n_edges_created,
            "n_duplicates_skipped": n_duplicates,
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "warnings": warnings,
            "status": "completed",
        }

    except Exception as exc:
        logger.error(f"Graph build failed: {exc}", exc_info=True)
        brun.status = "failed"
        brun.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"build_run_id": brun_id, "status": "failed", "error": str(exc)}


# Keep the legacy build_graph() as a convenience wrapper
def build_graph(db: Session, analysis_id: str) -> dict:
    """Legacy wrapper — build graph from a single analysis ID."""
    aid = validate_id(analysis_id, "analysis_id")
    # Detect which type of analysis this is
    run = db.query(ModelRun).filter(ModelRun.id == aid).first()
    if run:
        if run.model_type == "image":
            return build_graph_from_all_sources(db, image_analysis_id=aid, clear_existing=True)
        elif run.model_type == "sensor":
            return build_graph_from_all_sources(db, sensor_analysis_id=aid, clear_existing=True)
        elif run.model_type == "text":
            return build_graph_from_all_sources(db, text_analysis_id=aid, clear_existing=True)
    # Fallback: try as image analysis
    return build_graph_from_all_sources(db, image_analysis_id=aid, clear_existing=True)


# ---------------------------------------------------------------------------
# Graph retrieval
# ---------------------------------------------------------------------------

def get_graph_summary(db: Session, scope_id: Optional[str] = None) -> dict:
    """Return summary statistics for the graph."""
    q_nodes = db.query(GraphNode)
    q_edges = db.query(GraphEdge)
    if scope_id:
        sid = validate_id(scope_id, "scope_id")
        q_nodes = q_nodes.filter(GraphNode.analysis_id == sid)
        q_edges = q_edges.filter(GraphEdge.analysis_id == sid)

    nodes = q_nodes.all()
    edges = q_edges.all()

    by_type: dict[str, int] = {}
    for n in nodes:
        by_type[n.type] = by_type.get(n.type, 0) + 1

    by_rel: dict[str, int] = {}
    for e in edges:
        by_rel[e.type] = by_rel.get(e.type, 0) + 1

    by_verification: dict[str, int] = {}
    for e in edges:
        by_verification[e.verification_status] = by_verification.get(e.verification_status, 0) + 1

    return {
        "total_nodes": len(nodes),
        "total_edges": len(edges),
        "nodes_by_type": by_type,
        "edges_by_type": by_rel,
        "edges_by_verification": by_verification,
        "node_types_available": sorted(by_type.keys()),
        "relationship_types_available": sorted(by_rel.keys()),
    }


def get_graph_cytoscape(
    db: Session,
    analysis_id: Optional[str] = None,
    node_types: Optional[list[str]] = None,
    edge_types: Optional[list[str]] = None,
    verification_status: Optional[str] = None,
    limit: int = 500,
) -> dict:
    """Return graph in Cytoscape.js element format with optional filtering."""
    q_nodes = db.query(GraphNode)
    q_edges = db.query(GraphEdge)

    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q_nodes = q_nodes.filter(GraphNode.analysis_id == aid)
        q_edges = q_edges.filter(GraphEdge.analysis_id == aid)

    if node_types:
        q_nodes = q_nodes.filter(GraphNode.type.in_(node_types))
    if verification_status:
        q_edges = q_edges.filter(GraphEdge.verification_status == verification_status)
    if edge_types:
        q_edges = q_edges.filter(GraphEdge.type.in_(edge_types))

    nodes = q_nodes.limit(limit).all()
    edges = q_edges.limit(limit * 2).all()

    # Build node ID set for edge filtering
    node_ids = {str(n.id) for n in nodes}

    cy_nodes = [
        {
            "data": {
                "id": str(n.id),
                "label": n.label or n.node_id,
                "type": n.type,
                "node_id": n.node_id,
                "record_id": n.record_id,
                "source_file": n.source_file,
                "timestamp": n.timestamp.isoformat() if n.timestamp else None,
                "verification_status": n.verification_status,
                "confidence": n.confidence,
                "prediction": n.prediction,
                "score": n.score,
                "evidence": n.evidence,
                "analysis_id": str(n.analysis_id) if n.analysis_id else None,
            }
        }
        for n in nodes
    ]

    # Only include edges where both endpoints are in the filtered node set
    cy_edges = [
        {
            "data": {
                "id": str(e.id),
                "source": to_str(e.source_node_id),
                "target": to_str(e.target_node_id),
                "type": e.type,
                "verification_status": e.verification_status,
                "confidence": e.confidence,
                "evidence": e.evidence,
                "provenance": e.provenance,
                "analysis_id": str(e.analysis_id) if e.analysis_id else None,
            }
        }
        for e in edges
        if to_str(e.source_node_id) in node_ids and to_str(e.target_node_id) in node_ids
    ]

    return {"nodes": cy_nodes, "edges": cy_edges}


def get_node_detail(db: Session, node_id: str) -> dict:
    """Get full detail for a single graph node including neighbours."""
    nid = validate_id(node_id, "node_id")
    node = db.query(GraphNode).filter(GraphNode.id == nid).first()
    if not node:
        return {"error": "Node not found"}

    # Outgoing edges
    out_edges = db.query(GraphEdge).filter(GraphEdge.source_node_id == nid).limit(50).all()
    # Incoming edges
    in_edges = db.query(GraphEdge).filter(GraphEdge.target_node_id == nid).limit(50).all()

    def edge_dict(e):
        other_nid = to_str(e.target_node_id) if to_str(e.source_node_id) == nid else to_str(e.source_node_id)
        other_node = db.query(GraphNode).filter(GraphNode.id == other_nid).first()
        return {
            "edge_id": str(e.id),
            "type": e.type,
            "direction": "outgoing" if to_str(e.source_node_id) == nid else "incoming",
            "other_node_id": other_nid,
            "other_node_label": other_node.label if other_node else None,
            "other_node_type": other_node.type if other_node else None,
            "verification_status": e.verification_status,
            "evidence": e.evidence,
            "provenance": e.provenance,
        }

    return {
        "id": str(node.id),
        "node_id": node.node_id,
        "type": node.type,
        "label": node.label,
        "record_id": node.record_id,
        "source_dataset_id": str(node.source_dataset_id) if node.source_dataset_id else None,
        "source_file": node.source_file,
        "timestamp": node.timestamp.isoformat() if node.timestamp else None,
        "verification_status": node.verification_status,
        "confidence": node.confidence,
        "prediction": node.prediction,
        "score": node.score,
        "evidence": node.evidence,
        "properties": node.properties,
        "analysis_id": str(node.analysis_id) if node.analysis_id else None,
        "created_at": node.created_at.isoformat() if node.created_at else None,
        "connections": [edge_dict(e) for e in out_edges + in_edges],
        "n_outgoing": len(out_edges),
        "n_incoming": len(in_edges),
    }


def get_node_neighbours(db: Session, node_id: str, max_depth: int = 1) -> dict:
    """Get neighbours of a node up to max_depth hops."""
    nid = validate_id(node_id, "node_id")
    root = db.query(GraphNode).filter(GraphNode.id == nid).first()
    if not root:
        return {"error": "Node not found"}

    visited_nodes = {nid: root}
    visited_edges = []
    frontier = {nid}

    for _ in range(max_depth):
        next_frontier = set()
        for fid in frontier:
            out_edges = db.query(GraphEdge).filter(GraphEdge.source_node_id == fid).limit(20).all()
            in_edges = db.query(GraphEdge).filter(GraphEdge.target_node_id == fid).limit(20).all()
            for e in out_edges + in_edges:
                visited_edges.append(e)
                other = to_str(e.target_node_id) if to_str(e.source_node_id) == fid else to_str(e.source_node_id)
                if other not in visited_nodes:
                    n = db.query(GraphNode).filter(GraphNode.id == other).first()
                    if n:
                        visited_nodes[other] = n
                        next_frontier.add(other)
        frontier = next_frontier
        if not frontier:
            break

    return get_graph_cytoscape.__wrapped__(visited_nodes.values(), visited_edges) if hasattr(get_graph_cytoscape, "__wrapped__") else {
        "nodes": [
            {"data": {"id": str(n.id), "label": n.label, "type": n.type,
                      "verification_status": n.verification_status, "evidence": n.evidence}}
            for n in visited_nodes.values()
        ],
        "edges": [
            {"data": {"id": str(e.id), "source": to_str(e.source_node_id),
                      "target": to_str(e.target_node_id), "type": e.type,
                      "verification_status": e.verification_status}}
            for e in {str(e.id): e for e in visited_edges}.values()
        ],
    }


def search_graph(db: Session, query: str, limit: int = 20) -> list[dict]:
    """Search graph nodes by label or record_id."""
    if not query or len(query.strip()) < 2:
        return []
    q = query.strip().lower()
    nodes = db.query(GraphNode).filter(
        GraphNode.label.ilike(f"%{q}%")
    ).limit(limit).all()
    return [
        {"id": str(n.id), "type": n.type, "label": n.label,
         "record_id": n.record_id, "verification_status": n.verification_status}
        for n in nodes
    ]


def review_edge(
    db: Session,
    edge_id: str,
    action: str,
    justification: str,
    reviewed_by: str = "user",
) -> dict:
    """Review a graph edge — confirm, reject, or update verification status.

    action must be: "confirm", "reject"
    justification must be non-empty.
    """
    if not justification or not justification.strip():
        from app.core.errors import ValidationError
        raise ValidationError("justification must not be empty")
    if action not in ("confirm", "reject"):
        from app.core.errors import ValidationError
        raise ValidationError("action must be 'confirm' or 'reject'")

    eid = validate_id(edge_id, "edge_id")
    edge = db.query(GraphEdge).filter(GraphEdge.id == eid).first()
    if not edge:
        return {"error": "Edge not found"}

    prev_status = edge.verification_status
    new_status = "verified" if action == "confirm" else "rejected"

    db.add(GraphEdgeReview(
        edge_id=eid,
        action=action,
        previous_status=prev_status,
        new_status=new_status,
        justification=justification.strip(),
        reviewed_by=reviewed_by,
    ))
    edge.verification_status = new_status
    db.commit()

    return {
        "edge_id": edge_id,
        "action": action,
        "previous_status": prev_status,
        "new_status": new_status,
        "message": f"Edge {action}ed. Status updated from '{prev_status}' to '{new_status}'.",
    }


def get_edge_reviews(db: Session, edge_id: Optional[str] = None) -> list[dict]:
    """Get review history."""
    q = db.query(GraphEdgeReview)
    if edge_id:
        eid = validate_id(edge_id, "edge_id")
        q = q.filter(GraphEdgeReview.edge_id == eid)
    reviews = q.order_by(GraphEdgeReview.created_at.desc()).limit(100).all()
    return [
        {"id": str(r.id), "edge_id": str(r.edge_id), "action": r.action,
         "previous_status": r.previous_status, "new_status": r.new_status,
         "justification": r.justification, "reviewed_by": r.reviewed_by,
         "created_at": r.created_at.isoformat() if r.created_at else None}
        for r in reviews
    ]


def get_build_runs(db: Session) -> list[dict]:
    """List all graph build runs."""
    runs = db.query(GraphBuildRun).order_by(GraphBuildRun.created_at.desc()).limit(50).all()
    return [
        {"id": str(r.id), "status": r.status,
         "scope_id": str(
             r.image_analysis_id or r.sensor_analysis_id or r.text_analysis_id or r.fusion_run_id or r.id
         ),
         "image_analysis_id": str(r.image_analysis_id) if r.image_analysis_id else None,
         "sensor_analysis_id": str(r.sensor_analysis_id) if r.sensor_analysis_id else None,
         "text_analysis_id": str(r.text_analysis_id) if r.text_analysis_id else None,
         "fusion_run_id": str(r.fusion_run_id) if r.fusion_run_id else None,
         "n_nodes_created": r.n_nodes_created,
         "n_edges_created": r.n_edges_created,
         "n_duplicates_skipped": r.n_duplicates_skipped,
         "warnings": r.warnings or [],
         "created_at": r.created_at.isoformat() if r.created_at else None,
         "completed_at": r.completed_at.isoformat() if r.completed_at else None}
        for r in runs
    ]


def compute_graph_analytics(db: Session, analysis_id: Optional[str] = None) -> dict:
    """Compute graph analytics using NetworkX."""
    try:
        import networkx as nx
    except ImportError:
        return {"error": "networkx not installed. Run: pip install networkx"}

    q_nodes = db.query(GraphNode)
    q_edges = db.query(GraphEdge)
    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q_nodes = q_nodes.filter(GraphNode.analysis_id == aid)
        q_edges = q_edges.filter(GraphEdge.analysis_id == aid)

    nodes = q_nodes.limit(2000).all()
    edges = q_edges.limit(5000).all()

    if not nodes:
        return {"n_nodes": 0, "n_edges": 0, "disclaimer": "Graph is empty."}

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(str(n.id), type=n.type, label=n.label)
    for e in edges:
        src = to_str(e.source_node_id)
        tgt = to_str(e.target_node_id)
        if src and tgt:
            G.add_edge(src, tgt, type=e.type)

    deg = nx.degree_centrality(G)
    top_deg = sorted(deg.items(), key=lambda x: -x[1])[:10]

    top_bet = []
    if G.number_of_nodes() <= 500:
        try:
            bet = nx.betweenness_centrality(G)
            top_bet = sorted(bet.items(), key=lambda x: -x[1])[:10]
        except Exception:
            pass

    # Node labels for display
    node_labels = {str(n.id): n.label or n.node_id for n in nodes}

    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "connected_components": nx.number_connected_components(G.to_undirected()),
        "is_dag": nx.is_directed_acyclic_graph(G),
        "top_degree_centrality": [
            {"node_id": nid, "label": node_labels.get(nid, nid[:8]), "score": round(s, 4)}
            for nid, s in top_deg
        ],
        "top_betweenness_centrality": [
            {"node_id": nid, "label": node_labels.get(nid, nid[:8]), "score": round(s, 4)}
            for nid, s in top_bet
        ],
        "disclaimer": (
            "Graph metrics describe structural properties only — they do not prove causation. "
            "Degree centrality counts connections; betweenness centrality identifies bridge nodes. "
            "Neither metric identifies a physical root cause."
        ),
    }
