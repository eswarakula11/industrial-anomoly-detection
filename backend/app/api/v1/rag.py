"""RAG (Retrieval-Augmented Generation) endpoints — Phase 11.

Knowledge base management, semantic retrieval, and document management.
All retrieval scores are cosine/L2-derived similarities — NOT probabilities.
"""

import os
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import settings
from app.core.errors import create_response, NotFoundError, ValidationError
from app.db.id_helpers import validate_id
from app.rag.rag_service import (
    ingest_document,
    retrieve,
    get_document_detail,
    get_index_status,
    list_chunks,
    reindex_document,
)
from app.db.models.rag import Document

router = APIRouter()


# ---------------------------------------------------------------------------
# Knowledge base status
# ---------------------------------------------------------------------------

@router.get("/status")
async def rag_status(db: Session = Depends(get_db)):
    """Return current RAG index status and configuration."""
    return create_response(get_index_status(db))


# ---------------------------------------------------------------------------
# Document ingestion
# ---------------------------------------------------------------------------

@router.post("/ingest")
async def ingest_documents(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    """Upload and ingest technical documents (PDF, DOCX, TXT).

    Supported formats: PDF, DOCX, TXT.
    Each document is chunked, embedded with sentence-transformers/all-MiniLM-L6-v2,
    and stored in both FAISS (for retrieval) and the database (for provenance).

    Every chunk preserves: document_id, chunk_index, page, section, text.
    """
    upload_dir = os.path.join(settings.UPLOAD_DIR, "documents")
    os.makedirs(upload_dir, exist_ok=True)

    results = []
    for f in files:
        safe_name = os.path.basename(f.filename or "document")
        filepath = os.path.join(upload_dir, safe_name)
        content = await f.read()

        with open(filepath, "wb") as out:
            out.write(content)

        try:
            result = ingest_document(db, filepath, f.filename or safe_name)
            results.append(result)
        except Exception as exc:
            results.append({
                "title": f.filename,
                "error": str(exc),
                "status": "failed",
            })

    return create_response({"ingested": results, "n_documents": len(results)})


@router.post("/index")
async def index_document_by_path(body: dict, db: Session = Depends(get_db)):
    """Index a document already on disk by filepath.

    Body: { filepath, title }
    """
    filepath = body.get("filepath", "")
    title = body.get("title", os.path.basename(filepath))

    if not filepath:
        raise ValidationError("filepath is required")
    if not os.path.exists(filepath):
        raise NotFoundError(f"File not found: {filepath}")

    try:
        result = ingest_document(db, filepath, title)
        return create_response(result)
    except Exception as exc:
        raise ValidationError(f"Ingestion failed: {exc}")


# ---------------------------------------------------------------------------
# Document management
# ---------------------------------------------------------------------------

@router.get("/documents")
async def list_documents(db: Session = Depends(get_db)):
    """List all ingested documents with their indexing status."""
    documents = db.query(Document).order_by(Document.ingested_at.desc()).all()
    return create_response([
        {
            "id": str(d.id),
            "title": d.title,
            "source_file": d.source_file,
            "file_type": d.file_type,
            "document_type": d.document_type,
            "n_chunks": d.n_chunks,
            "n_tokens": d.n_tokens,
            "status": d.status or "indexed",
            "embedding_model": d.embedding_model,
            "ingested_at": d.ingested_at.isoformat() if d.ingested_at else None,
        }
        for d in documents
    ])


@router.get("/documents/{document_id}")
async def get_document(document_id: str, db: Session = Depends(get_db)):
    """Get document detail with chunk previews."""
    detail = get_document_detail(db, document_id)
    if detail is None:
        raise NotFoundError(f"Document {document_id} not found")
    return create_response(detail)


@router.post("/reindex/{document_id}")
async def reindex_doc(document_id: str, db: Session = Depends(get_db)):
    """Re-embed and re-index all chunks for a document."""
    result = reindex_document(db, document_id)
    if "error" in result:
        raise NotFoundError(result["error"])
    return create_response(result)


@router.delete("/index/{document_id}")
async def delete_document_index(document_id: str, db: Session = Depends(get_db)):
    """Delete document index entries (chunks + DB record).

    Does NOT delete the original source file from disk.
    """
    doc_id = validate_id(document_id, "document_id")
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise NotFoundError("Document not found")
    db.delete(doc)
    db.commit()
    return create_response({
        "document_id": document_id,
        "message": "Document index entries deleted. Original source file preserved on disk.",
    })


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str, db: Session = Depends(get_db)):
    """Delete document DB record and chunks (original file preserved)."""
    doc_id = validate_id(document_id, "document_id")
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise NotFoundError("Document not found")
    db.delete(doc)
    db.commit()
    return create_response({"document_id": document_id, "message": "Document deleted"})


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

@router.get("/chunks")
async def get_chunks(
    document_id: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
    db: Session = Depends(get_db),
):
    """List document chunks with pagination."""
    return create_response(list_chunks(db, document_id=document_id, page=page, page_size=page_size))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

@router.post("/retrieve")
async def retrieve_documents(body: dict, db: Session = Depends(get_db)):
    """Semantic search across indexed documents.

    Body: { query, top_k, document_id }

    Returns chunks ranked by cosine similarity to the query embedding.
    Similarity score is 1/(1+L2_distance) — NOT a probability.
    """
    query = body.get("query", "")
    top_k = int(body.get("top_k", 5))
    document_id = body.get("document_id")

    if not query:
        raise ValidationError("query is required")

    results = retrieve(db, query, top_k, document_id)
    return create_response({
        "results": results,
        "query": query,
        "n_results": len(results),
        "retrieval_method": "semantic",
        "score_semantics": "1 / (1 + L2_distance) — NOT a probability of factual correctness",
    })


@router.get("/index/status")
async def index_status(db: Session = Depends(get_db)):
    """Get current FAISS index status."""
    return create_response(get_index_status(db))
