# Tasks — RAG and LLM

| ID | Task | Status |
|----|------|--------|
| T-RAG-01 | Implement extract_text_from_file() (PDF/DOCX/TXT) | ⚠️ Outline |
| T-RAG-02 | Implement chunk_text() (word-based sliding window) | ⚠️ Outline |
| T-RAG-03 | Implement FAISS index singleton with get/save | ⚠️ Outline, persistence missing |
| T-RAG-04 | Implement FAISS index persistence: save on ingest, load on startup | ❌ |
| T-RAG-05 | Implement _chunk_id_map: faiss position → DocumentChunk.id | ❌ |
| T-RAG-06 | Implement ingest_document() end-to-end | ⚠️ Outline |
| T-RAG-07 | Implement retrieve() with FAISS search and DB chunk lookup | ⚠️ Outline |
| T-RAG-08 | Empty retrieval when no documents → [] not error | ⚠️ |
| T-RAG-09 | Store RetrievalResult rows on every query | ⚠️ |
| T-RAG-10 | DELETE document: remove from DB + rebuild FAISS index | ❌ |
| T-RAG-11 | Implement LLM client (OpenAI-compatible, lazy import) | ⚠️ Outline |
| T-RAG-12 | Implement "not configured" state when LLM_API_KEY absent | ⚠️ |
| T-RAG-13 | Implement build_evidence_prompt() with all 11 sections | ⚠️ Outline |
| T-RAG-14 | Implement build_evidence_summary() for provenance | ❌ |
| T-RAG-15 | Store Explanation with all provenance columns | ❌ |
| T-RAG-16 | GET /api/llm/explanations/{id} endpoint | ❌ |
| T-RAG-17 | Add FAISS index reload to app lifespan startup | ❌ |
| T-RAG-18 | Build RagKnowledgeBase.tsx: upload, list, search | ❌ |
| T-RAG-19 | Build LlmAssistant.tsx: context builder, generate, 11-section display | ❌ |
| T-RAG-20 | Build provenance sidebar (source_record_ids, chunk citations) | ❌ |
| T-RAG-21 | Build "LLM not configured" state with instructions | ❌ |
| T-RAG-22 | Build empty states for both pages | ❌ |
| T-RAG-23 | Write test: ingest TXT → n_chunks > 0 in DB | ❌ |
| T-RAG-24 | Write test: retrieve matching query → results non-empty | ❌ |
| T-RAG-25 | Write test: retrieve when no documents → [] | ❌ |
| T-RAG-26 | Write test: LLM without API key → not_configured status | ❌ |
| T-RAG-27 | Write test: explanation stored with source_record_ids | ❌ |
