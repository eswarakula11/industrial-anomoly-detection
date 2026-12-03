# Machine Learning Steering

## Overarching Rules
- All ML imports are LAZY — placed inside function bodies, never at module top-level.
- The backend server must start cleanly even if PyTorch, torchvision, sentence-transformers, faiss, or torch-geometric are not installed.
- Every prediction output retains: source_record_id, dataset_id, source_file, model_name, verification_status="inferred".
- Never fabricate anomaly scores, classification results, or feature attributions.

---

## Image Anomaly Detection

### Models
| Model | Type | When to use |
|-------|------|-------------|
| PatchCore (ResNet18 backbone) | Unsupervised | No labels — default |
| CNN Classifier (ResNet18/ResNet50/EfficientNet-B0) | Supervised | Labels available |
| Vision Transformer (ViT-B/16) | Supervised | Large labeled dataset |

### PatchCore Implementation Rules
- Feature extractor: pretrained ResNet18, hooks on `layer2` (512-dim, 14×14 spatial).
- Memory bank: coreset subsample at 10% ratio (configurable), capped at 50,000 patches.
- Anomaly score: max k-NN (k=1) L2 distance from test patch features to memory bank, normalized to [0,1].
- Anomaly map: reshape per-patch distances to 14×14 spatial grid, then upsample to original image size.
- Persist memory bank to disk as `.npy` file named by model run ID.

### CNN Classifier Rules
- Transfer learning: freeze backbone, train only the final linear head for ≥ 5 epochs.
- Grad-CAM hooks registered on `layer4[-1]` (ResNet) or `features[-1]` (EfficientNet).
- Grad-CAM heatmap saved as PNG overlay, path stored in `anomalies.localization_path`.

### Preprocessing
- Resize to 224×224, convert to RGB, normalize with ImageNet mean/std.
- Apply transform at inference time — do NOT save preprocessed images to disk.

---

## Sensor Anomaly Detection

### Temporal Structure Detection (mandatory gate)
Before selecting a model, detect whether the dataset has meaningful temporal structure:
- A timestamp column exists and is mapped.
- After sorting, the median interval is > 0 and std/median < 2 (roughly regular).
- If no temporal structure: use Isolation Forest or One-Class SVM only.
- If temporal structure exists: Autoencoder, LSTM, and GRU are available in addition.
- NEVER apply LSTM/GRU to independent non-temporal records.

### Models
| Model | Type | Requires labels | Requires temporal |
|-------|------|----------------|------------------|
| Isolation Forest | Unsupervised | No | No |
| One-Class SVM | Unsupervised | No | No |
| Autoencoder (PyTorch) | Unsupervised deep | No | Optional (improves if temporal) |
| Random Forest | Supervised | Yes | No |
| LSTM | Supervised/unsupervised | Optional | Yes |
| GRU | Supervised/unsupervised | Optional | Yes |

### Anomaly Scoring
- IsolationForest: `decision_function` negated and normalized to [0,1].
- Autoencoder: per-record reconstruction MSE, normalized; threshold = mean + 2×std.
- Random Forest: probability of anomaly class (index 1).
- LSTM/GRU: sigmoid output or reconstruction error normalized to [0,1].

### Sliding Window
- Default window size: 10 steps, stride: 1.
- Configurable via `params.window_size` and `params.stride`.
- Window labels (LSTM supervised): label of the last step in each window.

---

## Text Analysis

### Embedding Model
- Default: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast).
- Fallback when not installed: hash-based bag-of-words (clearly labeled as fallback).

### Entity Extraction (NER)
- Strategy: hybrid rule-based (industrial domain regex patterns) + transformer NER (`dslim/bert-base-NER`).
- Entity types: `machine`, `component`, `fault`, `symptom`, `failure_mode`, `maintenance_action`, `possible_cause`.
- Every extracted entity stores: entity_type, entity_text, span_start, span_end, confidence, text_record_id.
- Transformer NER is lazy-loaded; rule-based patterns always run as baseline.

### Semantic Search
- Embed query + all text records using the embedding model.
- Compute cosine similarity; return top-K with scores.
- Minimum similarity threshold: 0.1 (configurable).

---

## Multimodal Fusion

### Matching Strategies (applied in priority order)
1. Shared `inspection_id` or `event_id` → direct match.
2. Same `machine_id` + same `component_id` + timestamp within ±N minutes (default N=30).
3. Same `machine_id` + timestamp within ±N minutes.
4. User-supplied explicit mapping file (CSV with source_record_id columns for each modality).

- A group requires ≥ 2 modalities present to qualify as a matched group.
- Unmatched records are analysed independently and reported.

### Fusion Methods
| Method | Description |
|--------|-------------|
| Early (concatenation) | Concatenate embeddings from all present modalities, optionally reduce with PCA |
| Late (weighted average) | Combine per-modality anomaly scores with configurable weights |
| Attention | Soft weights over modality embeddings (trainable) |

---

## GNN Root-Cause Analysis

### Models (PyTorch Geometric)
| Model | When to use |
|-------|-------------|
| GCN | Default; simple and interpretable |
| GraphSAGE | Inductive; better for evolving graphs |
| GAT | When attention weights needed for interpretation |
| Exploratory baseline | Always available when no root-cause labels |

### Supervision Handling
- If root-cause labels exist in the dataset → supervised node classification or link prediction.
- If no labels → exploratory ranking: score = 0.4 × anomaly_proximity + 0.3 × degree_centrality + 0.3 × aggregated_anomaly_score.
- Supervision type stored in `root_cause_candidates.supervision_type` as `"trained"` or `"exploratory"`.
- Never display exploratory ranking results as if they were trained model outputs.

### Evidence Path Extraction
- BFS from each root-cause candidate to evidence nodes (anomaly, defect, symptom, technical_document).
- Maximum path depth: 4 hops.
- Up to 3 paths per candidate stored in `evidence_paths` JSON column.

---

## Explainability

| Modality | Method | Library | Output |
|----------|--------|---------|--------|
| Image | Grad-CAM | Custom (PyTorch hooks) | Heatmap PNG overlay |
| Image | PatchCore anomaly map | numpy reshape + upsample | Spatial anomaly map PNG |
| Sensor | SHAP TreeExplainer | shap | Per-feature attribution array |
| Sensor | SHAP KernelExplainer | shap | Per-feature attribution array |
| Sensor | Integrated Gradients | captum | Per-feature attribution |
| Text | LayerIntegratedGradients | captum | Token-level attribution scores |
| Graph | GNNExplainer | torch_geometric.explain | Important subgraph + node masks |

- Explanations are generated ON DEMAND (not automatically after every inference).
- Each explanation is stored with model_run_id, source_record_id, and method name.
- If a method is incompatible with the selected model, return a clear error — never a fake explanation.
