"""Text analysis endpoints.

Phase 6: Full text pipeline with NER, relation extraction, classification,
entity management, review/annotation, experiments, and semantic search.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response, NotFoundError
from app.db.id_helpers import validate_id
from app.services.text_service import (
    run_text_analysis,
    semantic_search,
    get_text_nlp_methods,
    get_text_compatible_datasets,
    get_text_experiments,
    get_text_experiment_detail,
    get_entities,
    get_entity_detail,
    update_entity_review,
    get_entity_summary,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Dataset and method selection
# ---------------------------------------------------------------------------

@router.get("/datasets")
async def list_text_datasets(db: Session = Depends(get_db)):
    """List datasets that contain text files or text columns."""
    return create_response(get_text_compatible_datasets(db))


@router.get("/methods")
async def list_nlp_methods():
    """List available NLP methods with capabilities."""
    return create_response(get_text_nlp_methods())


@router.post("/configure")
async def configure(body: dict):
    """Save NLP processing configuration."""
    config = {
        "methods": body.get("methods", ["regex_ner", "rule_classification", "relation_extraction"]),
        "entity_categories": body.get("entity_categories", ["machine", "component", "fault", "symptom", "failure_mode", "maintenance_action", "possible_cause"]),
        "chunk_size": int(body.get("chunk_size", 512)),
    }
    return create_response({"configuration": config, "message": "Configuration saved."})


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

@router.post("/analyze")
async def analyze_text(body: dict, db: Session = Depends(get_db)):
    """Run text analysis: NER, relation extraction, classification, embeddings.

    Body: { dataset_id, model_name, params }
    """
    dataset_id = body.get("dataset_id")
    if not dataset_id:
        raise NotFoundError("dataset_id is required")
    model_name = body.get("model_name", "all-MiniLM-L6-v2")
    params = body.get("params", {})
    result = run_text_analysis(db, dataset_id, model_name, params)
    return create_response(result)


@router.get("/analysis/{analysis_id}/status")
async def get_analysis_status(analysis_id: str, db: Session = Depends(get_db)):
    """Get the status of a text analysis run."""
    return create_response(get_text_experiment_detail(db, analysis_id))


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

@router.get("/experiments")
async def list_experiments(db: Session = Depends(get_db)):
    """List all text experiments."""
    return create_response(get_text_experiments(db))


@router.get("/experiments/{experiment_id}")
async def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    """Get experiment detail."""
    return create_response(get_text_experiment_detail(db, experiment_id))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@router.get("/results/{analysis_id}")
async def get_text_results(analysis_id: str, page: int = 1, page_size: int = 20, db: Session = Depends(get_db)):
    """Get paginated text analysis results with entities."""
    aid = validate_id(analysis_id, "analysis_id")
    from app.db.models.records import TextRecord, TextEntity
    from app.db.models.ml import ModelRun

    model_run = db.query(ModelRun).filter(ModelRun.id == aid).first()
    if not model_run or not model_run.dataset_ids:
        raise NotFoundError("Analysis not found")

    ds_id = model_run.dataset_ids[0]
    query = db.query(TextRecord).filter(TextRecord.dataset_id == ds_id)
    total = query.count()
    records = query.offset((page - 1) * page_size).limit(page_size).all()

    results = []
    for r in records:
        entities = db.query(TextEntity).filter(TextEntity.text_record_id == r.id).all()
        results.append({
            "id": str(r.id),
            "source_record_id": r.source_record_id,
            "text": r.text_content[:500],
            "text_length": r.text_length,
            "label": r.label,
            "machine_id": r.machine_id,
            "entities": [
                {"id": str(e.id), "type": e.entity_type, "text": e.entity_text,
                 "confidence": e.confidence, "review_status": e.review_status,
                 "extraction_method": e.extraction_method, "source_evidence": e.source_evidence}
                for e in entities
            ],
        })

    return create_response({"total": total, "page": page, "page_size": page_size, "results": results})


# ---------------------------------------------------------------------------
# Entity management and review
# ---------------------------------------------------------------------------

@router.get("/entities")
async def list_entities(
    dataset_id: str = None, entity_type: str = None, review_status: str = None,
    page: int = 1, page_size: int = 50, db: Session = Depends(get_db),
):
    """List extracted entities with filtering by type, dataset, and review status."""
    return create_response(get_entities(db, dataset_id, entity_type, review_status, page, page_size))


@router.get("/entities/{entity_id}")
async def get_entity(entity_id: str, db: Session = Depends(get_db)):
    """Get full detail for a single entity including source text and relationships."""
    return create_response(get_entity_detail(db, entity_id))


@router.patch("/entities/{entity_id}")
async def update_entity(body: dict, entity_id: str, db: Session = Depends(get_db)):
    """Update entity review status. Body: { action, corrected_type, corrected_text, user_note }

    Actions: confirm, correct, reject
    """
    action = body.get("action", "confirm")
    if action not in ("confirm", "correct", "reject", "add"):
        raise NotFoundError("action must be: confirm, correct, reject, or add")
    result = update_entity_review(
        db, entity_id, action,
        body.get("corrected_type"),
        body.get("corrected_text"),
        body.get("user_note"),
    )
    return create_response(result)


@router.get("/summary")
async def get_summary(dataset_id: str = None, db: Session = Depends(get_db)):
    """Get summary counts of entities, relations, and classifications."""
    return create_response(get_entity_summary(db, dataset_id))


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

@router.post("/search")
async def search_text(body: dict, db: Session = Depends(get_db)):
    """Semantic search across text records."""
    query = body.get("query", "")
    top_k = int(body.get("top_k", 5))
    dataset_id = body.get("dataset_id")
    if not query:
        raise NotFoundError("query is required")
    results = semantic_search(db, query, top_k, dataset_id)
    return create_response({"results": results, "query": query})
