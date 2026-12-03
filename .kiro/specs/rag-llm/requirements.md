# Requirements — RAG and LLM

## Overview
Ingest technical documents (PDF, DOCX, TXT) into a FAISS vector index. Retrieve relevant passages for queries. Generate 11-section evidence-grounded explanations using a configurable LLM. All explanations carry full provenance. LLM key never exposed to frontend.

## Current State
- Service `app/rag/rag_service.py`: stub ⚠️
- Service `app/llm/llm_service.py`: stub ⚠️
- API `/api/rag/*`: wired ⚠️
- API `/api/llm/explain`: wired ⚠️
- FAISS index persistence: not yet implemented ❌
- Frontend `RagKnowledgeBase.tsx` and `LlmAssistant.tsx`: empty state ❌

## Requirements

### REQ-RAG-01: Document Ingestion
- Accept: PDF (pdfplumber), DOCX (python-docx), TXT (direct read).
- Chunk text: sliding window with configurable size (default 512 words) and overlap (default 64 words).
- Embed each chunk using `sentence-transformers/all-MiniLM-L6-v2`.
- Add embeddings to FAISS flat L2 index.
- Persist FAISS index to `uploads/faiss_index/documents.faiss` after each ingest.
- Store in DB: Document (title, source_file, n_chunks, n_tokens) + DocumentChunk (text, page, section, embedding bytes, faiss_index position).

### REQ-RAG-02: Index Persistence
- On server startup: reload FAISS index from disk if exists.
- On every ingest: save index to disk.
- If index file missing → start with empty FAISS index (no error).

### REQ-RAG-03: Semantic Retrieval
- Embed query → FAISS search → top-K (configurable, default 5).
- Return per result: `text`, `document_title`, `page`, `section`, `source_file`, `relevance_score`.
- `relevance_score` = 1 / (1 + L2_distance), normalized to [0,1].
- Store retrieval query and results in `retrieval_results` table.
- When no documents ingested → return empty list, not an error.
- Never fabricate citations. Every result comes from an actual stored DocumentChunk.

### REQ-RAG-04: LLM Integration
- Configurable via env: `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` (OpenAI-compatible).
- If `LLM_API_KEY` is not set → return `{ "status": "not_configured", "message": "..." }`.
- Temperature: 0.3 (factual, low creativity).
- System prompt explicitly forbids fabricating findings.

### REQ-RAG-05: 11-Section Explanation Structure
LLM output must contain exactly these sections:
1. Detected anomaly
2. Affected machine
3. Affected component
4. Visual evidence
5. Sensor evidence
6. Text evidence
7. Ranked possible causes
8. Explanation for each candidate
9. Supporting document references
10. Recommended inspection
11. Missing evidence

### REQ-RAG-06: Evidence Grounding
LLM prompt must include actual data only:
- Real anomaly predictions from `anomalies` table.
- Real root-cause candidates from `root_cause_candidates` table.
- Real retrieved passages from FAISS (not fabricated).
- No synthetic data passed to LLM.

### REQ-RAG-07: Explanation Provenance (data-integrity requirement)
Stored in `explanations` table:
- `verification_status` = "inferred"
- `source_record_ids` = list of anomaly source_record_ids included
- `source_dataset_ids` = list of dataset UUIDs
- `source_files` = list of source filenames
- `retrieved_chunk_ids` = list of DocumentChunk UUIDs cited
- `root_cause_candidate_ids` = list of candidate IDs included
- `evidence_summary` = `{image: bool, sensor: bool, text: bool, graph: bool, rag: bool, missing: [...]}`

### REQ-RAG-08: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/rag/ingest | Upload + ingest documents |
| POST | /api/rag/retrieve | Semantic search |
| GET | /api/rag/documents | List ingested documents |
| DELETE | /api/rag/documents/{id} | Delete document + chunks + remove from index |
| POST | /api/llm/explain | Generate evidence-grounded explanation |
| GET | /api/llm/explanations/{id} | Retrieve stored explanation with provenance |

### REQ-RAG-09: Frontend

**RAG Knowledge Base page:**
- Document upload area (drag/drop or file picker).
- Document list (title, pages, chunks, ingested date).
- Search bar with results (passage, source, score).
- Delete document button.
- Empty state when no documents.

**LLM Assistant page:**
- Select analysis run (links anomalies + root-cause candidates).
- Toggle which evidence types to include.
- Generate button.
- 11-section structured output with [Model Prediction] [Evidence] [Interpretation] [Suggested Inspection] labels.
- Provenance sidebar showing source record IDs and chunk citations.
- "LLM not configured" state with instructions.

## Acceptance Criteria
- Ingest 1 PDF → n_chunks > 0 in DB.
- Retrieve with matching query → returns results with source_file and relevance_score.
- Retrieve when no documents → returns empty list.
- LLM with no API key → returns `{ "status": "not_configured" }`.
- Generated explanation stored with source_record_ids and evidence_summary.
- No fabricated citations in any LLM output.
