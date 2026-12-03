# Model Documentation

## Image Anomaly Detection Models

### PatchCore (unsupervised, default for unlabeled images)
- **Architecture**: Pretrained ResNet18/EfficientNet feature extractor + memory bank.
- **Training**: Build memory bank from normal images (coreset subsampling).
- **Inference**: k-NN distance from test features to memory bank → anomaly score.
- **Localization**: Per-patch distance reshaped to spatial anomaly map.
- **Explanation**: Anomaly map overlay (no Grad-CAM needed).

### CNN Classifier (supervised, when labels exist)
- **Architecture**: ResNet18 pretrained on ImageNet + custom classification head.
- **Training**: Fine-tune on labeled defect images.
- **Output**: Class probabilities + confidence.
- **Explanation**: Grad-CAM heatmap on last convolutional layer.

### EfficientNet
- **Architecture**: EfficientNet-B0/B1 pretrained + classification head.
- **Use case**: When higher accuracy needed and more data available.

### Vision Transformer (optional)
- **Architecture**: ViT-Base (google/vit-base-patch16-224) from HuggingFace.
- **Use case**: When large labeled dataset available for fine-tuning.

## Sensor Anomaly Detection Models

### Isolation Forest (unsupervised, default)
- **Algorithm**: sklearn IsolationForest.
- **Parameters**: contamination (default 0.05), random_state=42.
- **Output**: Anomaly label + anomaly score (decision_function).
- **Explanation**: SHAP TreeExplainer or feature importance.

### One-Class SVM (unsupervised)
- **Algorithm**: sklearn OneClassSVM.
- **Parameters**: nu (default 0.05), kernel='rbf'.

### Autoencoder (unsupervised, deep learning)
- **Architecture**: Encoder (input → dense → latent) + Decoder (latent → dense → reconstruction).
- **Anomaly score**: Reconstruction error (MSE).
- **Explanation**: Integrated Gradients (Captum).

### Random Forest (supervised, when labels exist)
- **Algorithm**: sklearn RandomForestClassifier.
- **Explanation**: SHAP TreeExplainer + feature_importances_.

### LSTM (sequential, when temporal structure exists)
- **Architecture**: LSTM layers → dense → output.
- **Input**: Sliding window of sensor readings (window_size default 10).
- **Use case**: Time-series anomaly detection with temporal dependencies.

### GRU (sequential)
- **Architecture**: GRU layers → dense → output.
- Similar to LSTM but fewer parameters.

### Temporal Transformer (optional)
- **Architecture**: Transformer encoder with positional encoding.
- **Use case**: Long-range temporal dependencies.

## Text Analysis Models

### Embedding Model
- **Model**: sentence-transformers/all-MiniLM-L6-v2 (384-dim).
- **Purpose**: Generate embeddings for semantic search and similarity.

### Classification
- **Approach**: BERT fine-tuning (if labeled) or embeddings + Logistic Regression.
- **Model**: bert-base-uncased (fine-tune) or all-MiniLM-L6-v2 + sklearn classifier.

### Entity Extraction (NER)
- **Approach**: Hybrid (domain regex patterns + transformer NER).
- **NER Model**: dslim/bert-base-NER (general) augmented with industrial domain patterns.
- **Entity types**: Machine, Component, Fault, Symptom, Failure mode, Maintenance action, Possible cause.

## GNN Models (PyTorch Geometric)

### GCN (Graph Convolutional Network)
- **Layers**: GCNConv (in_dim → hidden → out_dim).
- **Use case**: Homogeneous graph node classification.

### GraphSAGE
- **Layers**: SAGEConv with neighbor sampling.
- **Use case**: Inductive learning on large/evolving graphs.

### GAT (Graph Attention Network)
- **Layers**: GATConv with multi-head attention (heads=4).
- **Use case**: When attention weights provide interpretability.

### Exploratory Baseline (no supervision)
- **Algorithm**: Graph heuristics (degree centrality + anomaly proximity + score aggregation).
- **Use case**: When no root-cause labels available.
- **Label**: Clearly marked as "exploratory" in all outputs.

## Explainability Methods

| Modality | Method | Library |
|----------|--------|---------|
| Image | Grad-CAM | Custom (PyTorch hooks) |
| Image | Anomaly localization | PatchCore patch map |
| Sensor | SHAP | shap (TreeExplainer / KernelExplainer) |
| Sensor | Integrated Gradients | Captum |
| Text | Token attribution | Captum (LayerIntegratedGradients) |
| Graph | GNNExplainer | PyTorch Geometric |

## Model Selection Logic

```
Image:
  labels? → CNN Classifier (ResNet18) + Grad-CAM
  no labels? → PatchCore + anomaly map

Sensor:
  temporal? + labels? → LSTM/GRU classifier
  temporal? + no labels? → Autoencoder
  no temporal? + labels? → Random Forest
  no temporal? + no labels? → Isolation Forest (default)

Text:
  labels? → Fine-tuned BERT or embeddings + classifier
  no labels? → Embeddings + clustering + NER

Graph:
  root-cause labels? → Train GNN (GCN/GraphSAGE/GAT)
  no labels? → Exploratory ranking baseline
```

## Reproducibility
- All models use fixed random seeds (42 by default).
- Training config (model name, hyperparameters, dataset version) logged per experiment.
- Model weights saved with experiment metadata.
