# Tasks — Industrial Text Analysis

| ID | Task | Status |
|----|------|--------|
| T-TXT-01 | Text loading: CSV (text cols), TXT, DOCX, PDF | ⚠️ Outline exists |
| T-TXT-02 | Text preprocessing (strip, Unicode normalize, filter empty) | ⚠️ |
| T-TXT-03 | TextEmbeddingModel with lazy sentence-transformers import | ⚠️ |
| T-TXT-04 | Hash-BOW fallback when sentence-transformers not installed | ⚠️ |
| T-TXT-05 | Rule-based NER (7 entity types, regex patterns) | ⚠️ |
| T-TXT-06 | Transformer NER (dslim/bert-base-NER, lazy) | ⚠️ |
| T-TXT-07 | Entity deduplication (no overlapping spans) | ⚠️ |
| T-TXT-08 | Store TextRecord rows with source_record_id | ⚠️ Partial |
| T-TXT-09 | Store TextEntity rows with span info | ⚠️ Partial |
| T-TXT-10 | Optional: Logistic Regression classifier on embeddings | ❌ |
| T-TXT-11 | run_text_analysis() service end-to-end | ⚠️ Outline exists |
| T-TXT-12 | Semantic search: cosine similarity on in-memory embeddings | ❌ |
| T-TXT-13 | GET /api/text/results/{id}/entities endpoint | ❌ |
| T-TXT-14 | Fix UUID-string mismatch in text results query | ❌ |
| T-TXT-15 | Build TextAnalysis.tsx: dataset selector, run, results | ❌ |
| T-TXT-16 | Build entity highlight spans with color by type | ❌ |
| T-TXT-17 | Build semantic search bar with results list | ❌ |
| T-TXT-18 | Build empty state | ❌ |
| T-TXT-19 | Write test: encode 2 texts → shape (2, 384) | ❌ |
| T-TXT-20 | Write test: NER on known text extracts expected entity | ❌ |
| T-TXT-21 | Write test: TextRecord source_record_id preserved | ❌ |
| T-TXT-22 | Write test: semantic search returns score in [0,1] | ❌ |
