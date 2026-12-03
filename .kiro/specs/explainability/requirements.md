# Requirements — Explainable AI

## Overview
Generate model explanations on demand for image (Grad-CAM, anomaly map), sensor (SHAP, Integrated Gradients), text (token attribution), and graph (GNNExplainer) predictions. Explanations are stored with provenance. Incompatible method/model combinations return clear errors — never fabricated explanations.

## Current State
- Service `app/services/explainability_service.py`: dispatch stubs ⚠️
- API endpoints `/api/explain/*`: wired ⚠️
- Frontend `Explainability.tsx`: empty state ❌

## Requirements

### REQ-XAI-01: Image — Grad-CAM
- Compatible with: ResNet18, ResNet50, EfficientNet-B0 (CNN-based models only).
- NOT compatible with: PatchCore (use anomaly map instead), Isolation Forest.
- Input: model_run_id + image_record_id.
- Output: PNG overlay saved to `uploads/explanations/{model_run_id}/{record_id}_gradcam.png`.
- Store path in `explanations` table with source_record_id and model_run_id.

### REQ-XAI-02: Image — Anomaly Map (PatchCore)
- Input: anomaly run_id + image_record_id.
- Output: re-use the `localization_path` already stored in the Anomaly row.
- No additional computation needed.

### REQ-XAI-03: Sensor — SHAP
- Compatible with: Isolation Forest (TreeExplainer), Random Forest (TreeExplainer), Autoencoder/LSTM (KernelExplainer — sampled).
- Input: model_run_id + sensor_record_id.
- Output: JSON dict `{feature_name: shap_value}`.
- Stored in `explanations.structured_sections`.

### REQ-XAI-04: Sensor — Integrated Gradients
- Compatible with: Autoencoder, LSTM, GRU (PyTorch models).
- Uses Captum `IntegratedGradients`.
- Output: JSON array of per-feature attribution floats.

### REQ-XAI-05: Text — Token Attribution
- Compatible with: BERT-based classification models.
- Uses Captum `LayerIntegratedGradients` on the embedding layer.
- Output: list of `{token, attribution}` sorted by attribution magnitude.

### REQ-XAI-06: Graph — GNNExplainer
- Compatible with: GCN, GraphSAGE, GAT (trained PyG models only).
- Uses `torch_geometric.explain.Explainer` with `GNNExplainer` algorithm.
- Output: node_mask (which nodes are important) + edge_mask (which edges).
- Rendered by highlighting those nodes/edges in the Cytoscape graph.

### REQ-XAI-07: Incompatibility Handling
- If method is not compatible with selected model → return `{ "status": "incompatible", "message": "Grad-CAM is not compatible with PatchCore. Use anomaly map instead." }`.
- Never generate a fake explanation to avoid this message.

### REQ-XAI-08: Explanation Storage
Every explanation stored in `explanations` table with:
- `analysis_id` = model_run_id
- `verification_status` = "inferred"
- `source_record_ids` = [record_id]
- `evidence_summary` = {method, model_name, compatible: true}

### REQ-XAI-09: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/explain/image | Grad-CAM or anomaly map |
| POST | /api/explain/sensor | SHAP or Integrated Gradients |
| POST | /api/explain/text | Token attribution |
| POST | /api/explain/graph | GNNExplainer |

### REQ-XAI-10: Frontend
- Tabbed interface: Image | Sensor | Text | Graph.
- Each tab: select model run + record → generate → display.
- Image: side-by-side original + heatmap overlay with colorbar.
- Sensor: feature importance bar chart (horizontal, sorted by magnitude).
- Text: text with token-level color opacity from attribution scores.
- Graph: highlight explained nodes/edges in Cytoscape.
- Empty state when no models trained.

## Acceptance Criteria
- Grad-CAM on a real uploaded image + CNN model → overlay PNG created.
- SHAP for Isolation Forest → returns feature attribution dict.
- Incompatible request → returns clear error with suggestion.
- Every explanation stored with source_record_id and model_run_id.
