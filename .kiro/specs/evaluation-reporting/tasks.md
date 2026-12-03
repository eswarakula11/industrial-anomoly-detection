# Tasks — Evaluation and Reporting

| ID | Task | Status |
|----|------|--------|
| T-EVAL-01 | Implement _compute_metrics() (accuracy, precision, recall, F1, ROC-AUC) | ⚠️ Outline |
| T-EVAL-02 | Implement _split_by_machine() | ❌ |
| T-EVAL-03 | Implement _split_by_time() | ❌ |
| T-EVAL-04 | Implement _split_random() (stratified) | ❌ |
| T-EVAL-05 | Implement _get_labeled_data() for sensor/image/text | ❌ |
| T-EVAL-06 | Implement run_evaluation() service end-to-end | ⚠️ Outline |
| T-EVAL-07 | Return metrics message when no labels (not zeros) | ❌ |
| T-EVAL-08 | Run fusion experiments only when matched groups exist | ❌ |
| T-EVAL-09 | Implement Hit@K and MRR for root-cause ranking evaluation | ❌ |
| T-EVAL-10 | Implement Recall@K for RAG retrieval evaluation | ❌ |
| T-EVAL-11 | GET /api/evaluation/compare endpoint with best_by_metric | ❌ |
| T-EVAL-12 | Implement _generate_csv() for CSV reports | ⚠️ Outline |
| T-EVAL-13 | Implement _generate_pdf() using reportlab | ⚠️ Outline |
| T-EVAL-14 | Collect actual data for reports (anomalies, candidates, metrics) | ⚠️ |
| T-EVAL-15 | Report download endpoint (FileResponse) | ⚠️ |
| T-EVAL-16 | Build ModelEvaluation.tsx: experiment runner, list, detail | ❌ |
| T-EVAL-17 | Build confusion matrix heatmap component | ❌ |
| T-EVAL-18 | Build ROC/PR curve chart (Recharts LineChart) | ❌ |
| T-EVAL-19 | Build training history chart | ❌ |
| T-EVAL-20 | Build ExperimentComparison.tsx: multi-select, bar chart, table | ❌ |
| T-EVAL-21 | Build Reports.tsx: generate, list, download | ❌ |
| T-EVAL-22 | Build empty states (no experiments, no reports) | ❌ |
| T-EVAL-23 | Write test: metrics on labeled data → f1 in [0,1] | ❌ |
| T-EVAL-24 | Write test: no labels → metrics.message set | ❌ |
| T-EVAL-25 | Write test: PDF file created on disk | ❌ |
| T-EVAL-26 | Write test: CSV file parseable by pandas | ❌ |
