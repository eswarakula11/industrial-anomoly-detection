"""Knowledge graph API endpoints — Phase 8.

Endpoints under /api/graph/ for:
  - Graph construction from all upstream analysis outputs
  - Graph retrieval (Cytoscape.js, paginated nodes/edges, node detail)
  - Graph search
  - Graph analytics
  - Relationship review workflow
  - Graph export
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError, ValidationError
from app.db.id_helpers import validate_id
from app.services.graph_service import (
    build_graph, build_graph_from_all_sources,
    get_graph_cytoscape, get_graph_summary,
    get_node_detail, get_node_neighbours,
    search_graph, review_edge, get_edge_reviews,
    get_build_runs, compute_graph_analytics,
    NODE_TYPE_STYLES, RELATIONSHIP_TYPES,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

@router.post("/build")
async def build_graph_endpoint(body: dict, db: Session = Depends(get_db)):
    """Build the knowledge graph from upstream analysis outputs.

    Body (all optional — omit to skip a modality):
    {
        image_analysis_id,  sensor_analysis_id, text_analysis_id, fusion_run_id,
        analysis_id,        # legacy single-run field
        clear_existing      # bool, default false
    }

    At least one source must be provided.
    Graph is built from actual analysis results only — no fake nodes.
    """
    # Support both legacy `analysis_id` and new multi-source format
    analysis_id = body.get("analysis_id")
    if analysis_id:
        result = build_graph(db, analysis_id)
        return create_response(result)

    image_analysis_id = body.get("image_analysis_id")
    sensor_analysis_id = body.get("sensor_analysis_id")
    text_analysis_id = body.get("text_analysis_id")
    fusion_run_id = body.get("fusion_run_id")
    clear_existing = bool(body.get("clear_existing", False))

    if not any([image_analysis_id, sensor_analysis_id, text_analysis_id, fusion_run_id]):
        raise NotFoundError(
            "At least one source is required: image_analysis_id, sensor_analysis_id, "
            "text_analysis_id, or fusion_run_id."
        )

    result = build_graph_from_all_sources(
        db,
        image_analysis_id=image_analysis_id,
        sensor_analysis_id=sensor_analysis_id,
        text_analysis_id=text_analysis_id,
        fusion_run_id=fusion_run_id,
        clear_existing=clear_existing,
    )
    return create_response(result)


@router.post("/build/current-dataset")
async def build_current_dataset_graph(
    threshold: float = 0.5,
    method: str = "pearson",
    db: Session = Depends(get_db),
):
    from app.services.correlation_graph_service import build_active_correlation_graph
    return create_response(build_active_correlation_graph(db, threshold, method))


@router.post("/build/automatic")
async def build_graph_automatic(db: Session = Depends(get_db)):
    """Build directly from the latest available upstream analysis results."""
    from app.db.models.analysis import Anomaly
    from app.db.models.fusion import FusionRun

    latest_ids: dict[str, str | None] = {
        "image": None,
        "sensor": None,
        "text": None,
        "fusion": None,
    }

    for source in ("image", "sensor", "text"):
        anomaly = (
            db.query(Anomaly)
            .filter(Anomaly.source_type == source, Anomaly.analysis_id.isnot(None))
            .order_by(Anomaly.created_at.desc())
            .first()
        )
        if anomaly and anomaly.analysis_id:
            latest_ids[source] = str(anomaly.analysis_id)

    fusion = db.query(FusionRun).order_by(FusionRun.created_at.desc()).first()
    if fusion:
        latest_ids["fusion"] = str(fusion.id)

    if not any(latest_ids.values()):
        raise NotFoundError(
            "No analysis results are available. Run an image, sensor, text, or fusion analysis first."
        )

    result = build_graph_from_all_sources(
        db,
        image_analysis_id=latest_ids["image"],
        sensor_analysis_id=latest_ids["sensor"],
        text_analysis_id=latest_ids["text"],
        fusion_run_id=latest_ids["fusion"],
        clear_existing=False,
    )
    return create_response(result)


@router.post("/build/datasets/automatic")
async def build_dataset_graph_automatic(db: Session = Depends(get_db)):
    """Build graph elements directly from uploaded datasets, files, columns, and mappings."""
    from app.db.models.dataset import Dataset, DatasetFile, DatasetColumn, DatasetMapping
    from app.db.models.analysis import GraphNode, GraphEdge

    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    if not datasets:
        raise NotFoundError("No uploaded datasets are available.")

    scope_id = datasets[0].id

    def upsert_node(node_id: str, node_type: str, label: str, record_id: str | None = None,
                    source_file: str | None = None, evidence: str = "") -> GraphNode:
        existing = db.query(GraphNode).filter(
            GraphNode.analysis_id == scope_id,
            GraphNode.node_id == node_id,
        ).first()
        if existing:
            return existing
        node = GraphNode(
            analysis_id=scope_id,
            node_id=node_id,
            type=node_type,
            label=label,
            record_id=record_id,
            source_file=source_file,
            verification_status="verified",
            evidence=evidence,
        )
        db.add(node)
        db.flush()
        return node

    def add_edge(source: GraphNode, target: GraphNode, edge_type: str, evidence: str) -> None:
        exists = db.query(GraphEdge).filter(
            GraphEdge.analysis_id == scope_id,
            GraphEdge.source_node_id == source.id,
            GraphEdge.target_node_id == target.id,
            GraphEdge.type == edge_type,
        ).first()
        if exists:
            return
        db.add(GraphEdge(
            analysis_id=scope_id,
            source_node_id=source.id,
            target_node_id=target.id,
            type=edge_type,
            verification_status="verified",
            evidence=evidence,
            provenance="uploaded_dataset",
        ))

    n_nodes = 0
    n_edges = 0

    for dataset in datasets:
        dataset_id = str(dataset.id)
        dataset_node = upsert_node(
            f"dataset::{dataset_id}", "technical_document", dataset.name,
            record_id=dataset_id,
            evidence=f"Uploaded dataset: {dataset.type}, {dataset.n_records} records",
        )
        n_nodes += 1

        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == dataset_id).all()
        for file in files:
            file_node = upsert_node(
                f"dataset_file::{file.id}", "technical_document",
                file.original_filename or file.filename,
                record_id=str(file.id), source_file=file.filepath,
                evidence=f"File type: {file.file_type}; size: {file.file_size} bytes",
            )
            add_edge(dataset_node, file_node, "CONTAINS_FILE", "Dataset contains uploaded file")
            n_nodes += 1

        columns = db.query(DatasetColumn).filter(DatasetColumn.dataset_id == dataset.id).all()
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == dataset.id).all()
        mapping_by_column = {mapping.column_name: mapping.role for mapping in mappings}

        for column in columns:
            role = mapping_by_column.get(column.column_name)
            label = f"{column.column_name}" + (f" ({role})" if role else "")
            node_type = "sensor" if role and ("sensor" in role or role in ("timestamp", "machine_id")) else "component"
            column_node = upsert_node(
                f"dataset_column::{dataset_id}::{column.column_name}",
                node_type,
                label,
                record_id=str(column.id),
                evidence=f"Column type: {column.dtype}; missing: {column.n_missing}; unique: {column.n_unique}",
            )
            add_edge(dataset_node, column_node, "HAS_COLUMN", role or "Dataset column")
            n_nodes += 1

    db.commit()

    total_nodes = db.query(GraphNode).filter(GraphNode.analysis_id == scope_id).count()
    total_edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == scope_id).count()
    return create_response({
        "build_run_id": str(scope_id),
        "scope_id": str(scope_id),
        "n_nodes_created": n_nodes,
        "n_edges_created": n_edges,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "status": "completed",
        "source": "uploaded_datasets",
    })


@router.get("/build/runs")
async def list_build_runs(db: Session = Depends(get_db)):
    """List all graph build runs with their status and counts."""
    return create_response(get_build_runs(db))


@router.get("/build/{run_id}/status")
async def get_build_status(run_id: str, db: Session = Depends(get_db)):
    """Get status of a specific graph build run."""
    rid = validate_id(run_id, "run_id")
    from app.db.models.analysis import GraphBuildRun
    run = db.query(GraphBuildRun).filter(GraphBuildRun.id == rid).first()
    if not run:
        raise NotFoundError("Build run not found")
    return create_response({
        "id": str(run.id), "status": run.status,
        "n_nodes_created": run.n_nodes_created,
        "n_edges_created": run.n_edges_created,
        "n_duplicates_skipped": run.n_duplicates_skipped,
        "warnings": run.warnings or [],
        "error_message": run.error_message,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
    })


# ---------------------------------------------------------------------------
# Graph retrieval
# ---------------------------------------------------------------------------

@router.get("")
async def get_full_graph(
    analysis_id: str = None,
    node_types: str = None,  # comma-separated
    edge_types: str = None,
    verification_status: str = None,
    limit: int = 500,
    db: Session = Depends(get_db),
):
    """Get graph in Cytoscape.js element format with optional filtering.

    Returns { nodes: [...], edges: [...] } ready for direct use in CytoscapeComponent.
    """
    nt = node_types.split(",") if node_types else None
    et = edge_types.split(",") if edge_types else None
    return create_response(get_graph_cytoscape(
        db, analysis_id, nt, et, verification_status, limit
    ))


@router.get("/summary")
async def get_summary(analysis_id: str = None, db: Session = Depends(get_db)):
    """Get graph statistics: node/edge counts by type, verification status distribution."""
    return create_response(get_graph_summary(db, analysis_id))


@router.get("/schema")
async def get_schema():
    """Return node type styles and relationship types for the frontend legend."""
    return create_response({
        "node_types": NODE_TYPE_STYLES,
        "relationship_types": RELATIONSHIP_TYPES,
    })


@router.get("/nodes")
async def get_nodes(
    analysis_id: str = None,
    node_type: str = None,
    verification_status: str = None,
    page: int = 1,
    page_size: int = 50,
    db: Session = Depends(get_db),
):
    """Paginated node list with optional filtering."""
    from app.db.models.analysis import GraphNode
    q = db.query(GraphNode)
    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q = q.filter(GraphNode.analysis_id == aid)
    if node_type:
        q = q.filter(GraphNode.type == node_type)
    if verification_status:
        q = q.filter(GraphNode.verification_status == verification_status)
    total = q.count()
    nodes = q.offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "nodes": [
            {"id": str(n.id), "type": n.type, "label": n.label,
             "node_id": n.node_id, "record_id": n.record_id,
             "verification_status": n.verification_status,
             "confidence": n.confidence, "evidence": n.evidence,
             "source_file": n.source_file}
            for n in nodes
        ],
    })


@router.get("/nodes/{node_id}")
async def get_node(node_id: str, db: Session = Depends(get_db)):
    """Get full node detail including all connections."""
    return create_response(get_node_detail(db, node_id))


@router.get("/nodes/{node_id}/neighbors")
async def get_node_neighbors(node_id: str, depth: int = 1, db: Session = Depends(get_db)):
    """Get the neighbourhood subgraph around a node.

    Returns Cytoscape-format { nodes, edges } for the neighbourhood.
    depth=1 returns direct connections; depth=2 extends one more hop.
    """
    if depth < 1 or depth > 3:
        raise NotFoundError("depth must be 1, 2, or 3")
    return create_response(get_node_neighbours(db, node_id, max_depth=depth))


@router.get("/edges")
async def get_edges(
    analysis_id: str = None,
    edge_type: str = None,
    verification_status: str = None,
    page: int = 1,
    page_size: int = 50,
    db: Session = Depends(get_db),
):
    """Paginated edge list with optional filtering."""
    from app.db.models.analysis import GraphEdge
    from app.db.id_helpers import to_str
    q = db.query(GraphEdge)
    if analysis_id:
        aid = validate_id(analysis_id, "analysis_id")
        q = q.filter(GraphEdge.analysis_id == aid)
    if edge_type:
        q = q.filter(GraphEdge.type == edge_type)
    if verification_status:
        q = q.filter(GraphEdge.verification_status == verification_status)
    total = q.count()
    edges = q.offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "edges": [
            {"id": str(e.id), "type": e.type,
             "source": to_str(e.source_node_id),
             "target": to_str(e.target_node_id),
             "verification_status": e.verification_status,
             "evidence": e.evidence, "provenance": e.provenance}
            for e in edges
        ],
    })


@router.get("/edges/{edge_id}")
async def get_edge(edge_id: str, db: Session = Depends(get_db)):
    """Get full detail for a single edge."""
    eid = validate_id(edge_id, "edge_id")
    from app.db.models.analysis import GraphEdge
    from app.db.id_helpers import to_str
    edge = db.query(GraphEdge).filter(GraphEdge.id == eid).first()
    if not edge:
        raise NotFoundError("Edge not found")
    return create_response({
        "id": str(edge.id),
        "type": edge.type,
        "source": to_str(edge.source_node_id),
        "target": to_str(edge.target_node_id),
        "verification_status": edge.verification_status,
        "confidence": edge.confidence,
        "evidence": edge.evidence,
        "provenance": edge.provenance,
        "analysis_id": str(edge.analysis_id) if edge.analysis_id else None,
        "created_at": edge.created_at.isoformat() if edge.created_at else None,
    })


# ---------------------------------------------------------------------------
# Search and analytics
# ---------------------------------------------------------------------------

@router.get("/search")
async def search(q: str = "", limit: int = 20, db: Session = Depends(get_db)):
    """Search nodes by label (case-insensitive substring match)."""
    if not q or len(q.strip()) < 2:
        raise NotFoundError("Query must be at least 2 characters")
    return create_response(search_graph(db, q, limit))


@router.get("/analytics")
async def get_analytics(analysis_id: str = None, db: Session = Depends(get_db)):
    """Compute and return graph analytics (degree centrality, components, etc.).

    Important: Graph metrics are structural properties only.
    They do not prove causation or identify physical root causes.
    """
    return create_response(compute_graph_analytics(db, analysis_id))


# ---------------------------------------------------------------------------
# Legacy endpoints (for backward compatibility with existing frontend)
# ---------------------------------------------------------------------------

@router.get("/{analysis_id}")
async def get_graph_legacy(analysis_id: str, db: Session = Depends(get_db)):
    """Legacy: Get full graph for a given analysis_id in Cytoscape.js format."""
    return create_response(get_graph_cytoscape(db, analysis_id))


@router.get("/{analysis_id}/nodes")
async def get_analysis_nodes(analysis_id: str, page: int = 1, page_size: int = 100, db: Session = Depends(get_db)):
    """Legacy: Paginated nodes for a specific analysis_id."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.analysis import GraphNode
    q = db.query(GraphNode).filter(GraphNode.analysis_id == aid)
    total = q.count()
    nodes = q.offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "nodes": [
            {"id": str(n.id), "node_id": n.node_id, "type": n.type, "label": n.label,
             "record_id": n.record_id, "verification_status": n.verification_status,
             "confidence": n.confidence, "evidence": n.evidence}
            for n in nodes
        ],
    })


@router.get("/{analysis_id}/edges")
async def get_analysis_edges(analysis_id: str, page: int = 1, page_size: int = 100, db: Session = Depends(get_db)):
    """Legacy: Paginated edges for a specific analysis_id."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.analysis import GraphEdge
    from app.db.id_helpers import to_str
    q = db.query(GraphEdge).filter(GraphEdge.analysis_id == aid)
    total = q.count()
    edges = q.offset((page - 1) * page_size).limit(page_size).all()
    return create_response({
        "total": total, "page": page, "page_size": page_size,
        "edges": [
            {"id": str(e.id), "source": to_str(e.source_node_id), "target": to_str(e.target_node_id),
             "type": e.type, "verification_status": e.verification_status,
             "confidence": e.confidence, "evidence": e.evidence}
            for e in edges
        ],
    })


@router.get("/{analysis_id}/analytics")
async def get_analysis_analytics(analysis_id: str, db: Session = Depends(get_db)):
    """Legacy: Analytics for a specific analysis_id."""
    return create_response(compute_graph_analytics(db, analysis_id))


@router.get("/{analysis_id}/export")
async def export_graph(analysis_id: str, format: str = "json", db: Session = Depends(get_db)):
    """Export graph as JSON."""
    return create_response(get_graph_cytoscape(db, analysis_id))


# ---------------------------------------------------------------------------
# Relationship review
# ---------------------------------------------------------------------------

@router.post("/edges/{edge_id}/review")
async def review_edge_endpoint(edge_id: str, body: dict, db: Session = Depends(get_db)):
    """Review a graph edge — confirm or reject its verification status.

    Body: { action: "confirm" | "reject", justification: "mandatory text" }

    Justification is MANDATORY. Users must provide a reason for review decisions.
    """
    action = body.get("action", "")
    justification = (body.get("justification") or "").strip()
    if not justification:
        raise ValidationError("justification is required and must not be empty")
    if action not in ("confirm", "reject"):
        raise ValidationError("action must be 'confirm' or 'reject'")

    result = review_edge(db, edge_id, action, justification,
                         reviewed_by=body.get("reviewed_by", "user"))
    return create_response(result)


@router.get("/reviews")
async def list_reviews(edge_id: str = None, db: Session = Depends(get_db)):
    """List all edge reviews, optionally filtered by edge_id."""
    return create_response(get_edge_reviews(db, edge_id))
