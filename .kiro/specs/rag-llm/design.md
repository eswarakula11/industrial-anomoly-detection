# Design — RAG and LLM

## RAG Pipeline

```
Document file (PDF/DOCX/TXT)
  │
  ▼
extract_text_from_file(filepath) → full text string
  PDF: pdfplumber, page by page
  DOCX: python-docx, paragraph by paragraph
  TXT: direct read
  │
  ▼
chunk_text(text, chunk_size=512, overlap=64) → list[str]
  word-based sliding window
  minimum chunk length: 10 words (skip shorter)
  │
  ▼
embedding_model.encode(chunks) → np.ndarray (n, 384)
  │
  ▼
faiss_index.add(embeddings.astype(np.float32))
  save_index_to_disk()
  │
  ▼
Store in DB:
  Document row (title, source_file, n_chunks, n_tokens)
  DocumentChunk rows (document_id, chunk_index, text, page, embedding bytes, faiss_index position)
```

## FAISS Index Management

```python
# Singleton pattern in rag_service.py
_faiss_index = None
_chunk_id_map = []  # maps faiss position → DocumentChunk.id (UUID string)

def get_faiss_index():
    global _faiss_index
    if _faiss_index is None:
        index_path = os.path.join(settings.RAG_INDEX_PATH, "documents.faiss")
        if os.path.exists(index_path):
            import faiss
            _faiss_index = faiss.read_index(index_path)
        else:
            import faiss
            _faiss_index = faiss.IndexFlatL2(384)
    return _faiss_index

def save_faiss_index():
    import faiss
    os.makedirs(settings.RAG_INDEX_PATH, exist_ok=True)
    faiss.write_index(_faiss_index, os.path.join(settings.RAG_INDEX_PATH, "documents.faiss"))
```

## Retrieval

```python
def retrieve(db, query, top_k=5, document_id=None):
    model = get_embedding_model()  # lazy
    index = get_faiss_index()
    
    if index.ntotal == 0:
        return []  # no documents ingested
    
    q_emb = model.encode([query])[0].astype(np.float32).reshape(1, -1)
    distances, positions = index.search(q_emb, min(top_k, index.ntotal))
    
    results = []
    for dist, pos in zip(distances[0], positions[0]):
        if pos < 0: continue
        chunk = db.query(DocumentChunk).filter(DocumentChunk.faiss_index == int(pos)).first()
        if not chunk: continue
        if document_id and str(chunk.document_id) != document_id: continue
        doc = chunk.document
        results.append({
            "chunk_id": str(chunk.id),
            "text": chunk.text[:1000],
            "document_title": doc.title,
            "page": chunk.page,
            "section": chunk.section,
            "source_file": doc.source_file,
            "relevance_score": float(1.0 / (1.0 + dist)),
        })
    
    # Store retrieval record
    db.add(RetrievalResult(query=query, retrieved_chunks=results, top_k=top_k))
    db.commit()
    return results
```

## LLM Evidence Prompt Builder

```python
SYSTEM_PROMPT = """You are an industrial anomaly analysis assistant.
Generate evidence-grounded explanations using ONLY the provided data.
Do NOT invent findings, citations, sensor values, or equipment details.
If evidence is absent for a section, write: "No evidence available for this section."
Clearly distinguish: [Model Prediction] vs [Retrieved Evidence] vs [Interpretation] vs [Suggested Inspection]."""

def build_evidence_prompt(context: dict) -> str:
    return f"""
## Analysis Context

### Detected Anomalies (from ML models)
{json.dumps(context.get("anomalies", []), indent=2)}

### Root-Cause Candidates
{json.dumps(context.get("root_causes", []), indent=2)}

### Retrieved Document Passages
{json.dumps(context.get("rag_passages", []), indent=2)}

### Graph Evidence Paths
{json.dumps(context.get("graph_paths", []), indent=2)}

---
Generate a structured report with exactly these 11 sections:
1. Detected anomaly
2. Affected machine
3. Affected component
4. Visual evidence
5. Sensor evidence
6. Text evidence
7. Ranked possible causes
8. Explanation for each candidate
9. Supporting document references (cite actual retrieved passages only)
10. Recommended inspection
11. Missing evidence (list what evidence was unavailable)

Label each section clearly. Use [Model Prediction], [Evidence], [Interpretation], [Suggested Inspection] prefixes.
"""
```

## Explanation Provenance Builder

```python
def build_evidence_summary(anomalies, candidates, rag_passages, graph_paths):
    return {
        "image": any(a["source_type"] == "image" for a in anomalies),
        "sensor": any(a["source_type"] == "sensor" for a in anomalies),
        "text": any(a["source_type"] == "text" for a in anomalies),
        "graph": len(graph_paths) > 0,
        "rag": len(rag_passages) > 0,
        "missing": [
            m for m, present in [
                ("image evidence", any(a["source_type"]=="image" for a in anomalies)),
                ("sensor evidence", any(a["source_type"]=="sensor" for a in anomalies)),
                ("document references", len(rag_passages)>0),
            ] if not present
        ]
    }
```
