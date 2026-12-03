"""RAG service — document ingestion, chunking, embedding, FAISS storage, semantic retrieval."""

import os
import logging
import numpy as np
from typing import Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models.rag import Document, DocumentChunk, RetrievalResult

logger = logging.getLogger("industrial_ai.rag")

# Lazy-loaded globals
_faiss_index = None
_embedding_model = None


def get_embedding_model():
    """Lazy-load the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer

            _embedding_model = SentenceTransformer(settings.RAG_EMBEDDING_MODEL)
            logger.info(f"Loaded RAG embedding model: {settings.RAG_EMBEDDING_MODEL}")
        except ImportError:
            logger.warning("sentence-transformers not installed")
            _embedding_model = None
    return _embedding_model


def get_faiss_index():
    """Lazy-load or create FAISS index."""
    global _faiss_index
    if _faiss_index is None:
        try:
            import faiss

            dim = 384  # MiniLM-L6-v2 dimension
            _faiss_index = faiss.IndexFlatL2(dim)
            logger.info(f"Created FAISS index (dim={dim})")
        except ImportError:
            logger.warning("faiss not installed")
            return None
    return _faiss_index


def extract_text_from_file(filepath: str) -> str:
    """Extract text from PDF, DOCX, or TXT file."""
    ext = filepath.rsplit(".", 1)[-1].lower()

    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    elif ext == "pdf":
        try:
            import pdfplumber

            text_parts = []
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    text_parts.append(page.extract_text() or "")
            return "\n".join(text_parts)
        except ImportError:
            raise ValueError("pdfplumber not installed for PDF extraction")
    elif ext == "docx":
        try:
            from docx import Document as DocxDocument

            doc = DocxDocument(filepath)
            return "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            raise ValueError("python-docx not installed for DOCX extraction")
    else:
        raise ValueError(f"Unsupported document format: {ext}")


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.strip()) > 10:  # skip very short chunks
            chunks.append(chunk)
    return chunks


def ingest_document(db: Session, filepath: str, title: str) -> dict:
    """Ingest a document: extract text, chunk, embed, store in FAISS + DB.

    Returns:
        dict with document_id, n_chunks, n_tokens
    """
    # Extract text
    text = extract_text_from_file(filepath)
    if not text.strip():
        raise ValueError("No text could be extracted from the document")

    # Get file type
    ext = filepath.rsplit(".", 1)[-1].lower()

    # Create document record
    doc = Document(
        title=title,
        source_file=os.path.basename(filepath),
        file_type=ext,
        n_tokens=len(text.split()),
    )
    db.add(doc)
    db.flush()

    # Chunk text
    chunks = chunk_text(text, settings.RAG_CHUNK_SIZE, settings.RAG_CHUNK_OVERLAP)
    doc.n_chunks = len(chunks)

    # Generate embeddings
    model = get_embedding_model()
    index = get_faiss_index()

    for i, chunk_text_content in enumerate(chunks):
        embedding = None
        if model is not None:
            emb = model.encode([chunk_text_content])[0]
            embedding = np.array(emb, dtype=np.float32).tobytes()

            if index is not None:
                index.add(np.array([emb], dtype=np.float32))

        db_chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=i,
            text=chunk_text_content,
            token_count=len(chunk_text_content.split()),
            embedding=embedding,
            faiss_index=index.ntotal - 1 if index else i,
        )
        db.add(db_chunk)

    db.commit()

    logger.info(f"Ingested document '{title}': {len(chunks)} chunks")

    return {
        "document_id": str(doc.id),
        "title": title,
        "n_chunks": len(chunks),
        "n_tokens": len(text.split()),
    }


def retrieve(db: Session, query: str, top_k: int = 5, document_id: Optional[str] = None) -> list[dict]:
    """Semantic search across ingested documents.

    Returns:
        list of {text, document_title, page, section, source_file, relevance_score}
    """
    model = get_embedding_model()
    index = get_faiss_index()

    if model is None or index is None or index.ntotal == 0:
        return []

    # Embed query
    query_emb = model.encode([query])[0].astype(np.float32).reshape(1, -1)

    # Search FAISS
    k = min(top_k, index.ntotal)
    distances, indices = index.search(query_emb, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue

        # Get chunk from DB
        chunk = db.query(DocumentChunk).filter(DocumentChunk.faiss_index == int(idx)).first()
        if not chunk:
            continue

        if document_id:
            import uuid as uuid_mod
            if str(chunk.document_id) != document_id:
                continue

        doc = chunk.document
        results.append({
            "text": chunk.text[:1000],
            "document_title": doc.title,
            "page": chunk.page,
            "section": chunk.section,
            "source_file": doc.source_file,
            "relevance_score": float(1.0 / (1.0 + dist)),  # convert L2 distance to similarity
        })

    # Store retrieval result
    retrieval_result = RetrievalResult(
        query=query,
        retrieved_chunks=[{"chunk_id": str(r.get("document_title", "")), "text": r["text"][:200], "score": r["relevance_score"]} for r in results],
        top_k=top_k,
    )
    db.add(retrieval_result)
    db.commit()

    return results


# ---------------------------------------------------------------------------
# Phase 11 extensions: document management, conversations, investigation
# ---------------------------------------------------------------------------

def get_document_detail(db: Session, document_id: str) -> Optional[dict]:
    """Get full detail for a document including chunk previews."""
    from app.db.id_helpers import validate_id
    try:
        did = validate_id(document_id, "document_id")
    except Exception:
        return None

    doc = db.query(Document).filter(Document.id == did).first()
    if not doc:
        return None

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == did)
        .order_by(DocumentChunk.chunk_index)
        .limit(5)
        .all()
    )

    return {
        "id": str(doc.id),
        "title": doc.title,
        "source_file": doc.source_file,
        "file_type": doc.file_type,
        "n_pages": doc.n_pages,
        "n_chunks": doc.n_chunks,
        "n_tokens": doc.n_tokens,
        "document_type": doc.document_type,
        "status": doc.status,
        "embedding_model": doc.embedding_model,
        "ingested_at": doc.ingested_at.isoformat() if doc.ingested_at else None,
        "chunk_previews": [
            {"index": c.chunk_index, "text": c.text[:300], "page": c.page, "section": c.section}
            for c in chunks
        ],
    }


def get_index_status(db: Session) -> dict:
    """Return current RAG index status."""
    n_docs = db.query(Document).count()
    n_chunks = db.query(DocumentChunk).count()
    n_indexed = db.query(DocumentChunk).filter(DocumentChunk.embedding.isnot(None)).count()
    n_retrievals = db.query(RetrievalResult).count()

    model = None
    index = None
    try:
        model = get_embedding_model()
    except Exception as exc:
        logger.warning(f"Embedding model unavailable in status check: {exc}")
    try:
        index = get_faiss_index()
    except Exception as exc:
        logger.warning(f"FAISS unavailable in status check: {exc}")

    return {
        "n_documents": n_docs,
        "n_chunks": n_chunks,
        "n_indexed_chunks": n_indexed,
        "n_retrievals": n_retrievals,
        "embedding_model": settings.RAG_EMBEDDING_MODEL,
        "embedding_model_loaded": model is not None,
        "faiss_index_size": index.ntotal if index else 0,
        "faiss_available": index is not None,
        "index_path": settings.RAG_INDEX_PATH,
    }


def list_chunks(db: Session, document_id: Optional[str] = None, page: int = 1, page_size: int = 20) -> dict:
    """Paginated list of document chunks."""
    q = db.query(DocumentChunk)
    if document_id:
        from app.db.id_helpers import validate_id
        try:
            did = validate_id(document_id, "document_id")
            q = q.filter(DocumentChunk.document_id == did)
        except Exception:
            pass

    total = q.count()
    offset = (page - 1) * page_size
    chunks = q.order_by(DocumentChunk.created_at.desc(), DocumentChunk.chunk_index).offset(offset).limit(page_size).all()

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [
            {
                "id": str(c.id),
                "document_id": str(c.document_id),
                "chunk_index": c.chunk_index,
                "text": c.text[:300],
                "page": c.page,
                "section": c.section,
                "token_count": c.token_count,
                "has_embedding": c.embedding is not None,
            }
            for c in chunks
        ],
    }


def reindex_document(db: Session, document_id: str) -> dict:
    """Re-embed all chunks for a document."""
    from app.db.id_helpers import validate_id
    did = validate_id(document_id, "document_id")
    doc = db.query(Document).filter(Document.id == did).first()
    if not doc:
        return {"error": f"Document {document_id} not found"}

    model = get_embedding_model()
    index = get_faiss_index()

    if model is None:
        doc.status = "failed"
        doc.error_message = "Embedding model not available. Install sentence-transformers."
        db.commit()
        return {"error": "Embedding model not available", "document_id": document_id}

    chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == did).all()
    n_reindexed = 0

    for chunk in chunks:
        emb = model.encode([chunk.text])[0]
        chunk.embedding = np.array(emb, dtype=np.float32).tobytes()
        if index is not None:
            index.add(np.array([emb], dtype=np.float32))
            chunk.faiss_index = index.ntotal - 1
        n_reindexed += 1

    doc.status = "indexed"
    doc.embedding_model = settings.RAG_EMBEDDING_MODEL
    db.commit()

    return {
        "document_id": document_id,
        "n_reindexed": n_reindexed,
        "status": "indexed",
    }
