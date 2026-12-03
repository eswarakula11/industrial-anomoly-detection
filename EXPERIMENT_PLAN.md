# Experiment Plan

## Experiment Types

### 1. Image-Only Anomaly Detection
- **Models**: PatchCore (unsupervised), CNN Classifier (supervised).
- **Metrics**: AUROC, F1, Precision, Recall (image-level). Pixel-level AUROC if localization available.
- **Split**: By machine (if machine IDs) or random 80/20.

### 2. Sensor-Only Anomaly Detection
- **Models**: Isolation Forest, One-Class SVM, Autoencoder, Random Forest, LSTM.
- **Metrics**: AUROC, F1, PR-AUC, Confusion Matrix.
- **Split**: By time (temporal split, last 20% as test) for sequential models. By machine for point-based.

### 3. Text-Only Analysis
- **Models**: BERT fine-tuned or embeddings + classifier.
- **Metrics**: Accuracy, F1, Precision, Recall (classification). Entity extraction F1 if ground truth available.
- **Split**: Random 80/20 (stratified by label).

### 4. Image + Sensor Fusion
- **Prerequisite**: Matched records (shared machine/inspection ID or timestamp proximity).
- **Models**: Concatenation fusion + classifier, late fusion.
- **Metrics**: Same as individual modalities + fusion improvement over single modality.
- **Split**: By machine to prevent leakage.

### 5. Image + Text Fusion
- **Prerequisite**: Matched records.
- **Models**: Concatenation, attention fusion.
- **Metrics**: F1, AUROC, improvement over single modality.

### 6. Sensor + Text Fusion
- **Prerequisite**: Matched records.
- **Models**: Concatenation, late fusion.
- **Metrics**: F1, AUROC, improvement over single modality.

### 7. Full Multimodal Fusion
- **Prerequisite**: Matched records with all three modalities present.
- **Models**: Early fusion (concat), attention fusion.
- **Metrics**: F1, AUROC, confusion matrix. Compare vs. best single modality.

### 8. Graph Analysis
- **Models**: GCN, GraphSAGE, GAT (node classification).
- **Metrics**: Node classification F1, AUROC (if labels). Graph structure metrics.
- **Split**: Transductive split (train/test nodes on same graph).

### 9. Root-Cause Ranking
- **Models**: GNN scoring or exploratory baseline.
- **Metrics**: Hit@K (K=1,3,5,10), MRR.
- **Prerequisite**: Root-cause ground truth labels (rare). If unavailable: exploratory ranking only (no accuracy claimed).

### 10. RAG Retrieval
- **Models**: FAISS + sentence-transformers.
- **Metrics**: Retrieval Recall@K (K=1,5,10), MRR.
- **Prerequisite**: Relevance judgments (query → relevant document IDs). If unavailable: qualitative evaluation only.

### 11. LLM Explanation Grounding
- **Models**: Configurable LLM (OpenAI-compatible).
- **Metrics**: Citation correctness (do cited passages exist?), evidence-grounding score (does explanation reference actual data?).
- **Prerequisite**: Human or automated evaluation of generated explanations.

## Evaluation Protocol

### Data Leakage Prevention
- **Sensor sequential**: Split by time (last 20% as test set).
- **Cross-modal**: Split by machine (all records of a machine in same split).
- **Graph**: Transductive split (label split, same graph structure).

### Reproducibility
- Fixed random seeds (42).
- All configs logged in experiment record.
- Model weights saved with experiment.
- Dataset version tracked.

### Experiment Tracking
Each experiment records:
- Experiment type, model name, hyperparameters.
- Dataset IDs used.
- Split method and ratio.
- Training history (loss/metrics per epoch for deep models).
- Final metrics (all computed values).
- Status: pending, running, completed, failed.
- Timestamps: created, started, completed.

### Comparison
- Select multiple experiments → side-by-side metrics table.
- Bar charts for key metrics.
- Highlight best model per metric.
- Only actual results displayed.

## Running Experiments
1. Navigate to Model Evaluation page.
2. Select experiment type.
3. Select dataset(s) and model.
4. Configure split method and parameters.
5. Click Run (background job with progress tracking).
6. View results in experiment detail.
7. Compare with other experiments in Experiment Comparison page.

## Fusion Experiment Constraints
Fusion experiments (types 4-7) only run when matched records exist. If no matching is possible (no shared IDs, no timestamps), the system displays a warning and the experiment is skipped with an explanation — no fake fusion results are generated.
