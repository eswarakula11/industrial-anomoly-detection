# Design — Explainable AI

## Dispatch Service

```python
# app/services/explainability_service.py

COMPATIBLE_METHODS = {
    "grad_cam": {"resnet18", "resnet50", "efficientnet_b0"},
    "anomaly_map": {"patchcore"},
    "shap_tree": {"isolation_forest", "random_forest"},
    "shap_kernel": {"autoencoder"},
    "integrated_gradients": {"autoencoder", "lstm", "gru"},
    "token_attribution": {"bert", "bert_classifier"},
    "gnn_explainer": {"gcn", "sage", "gat"},
}

def explain_image(db, model_run_id, image_record_id, method="auto"):
    model_run = db.query(ModelRun).filter(ModelRun.id == model_run_id).first()
    model_name = model_run.model_name
    
    if method == "auto":
        method = "grad_cam" if model_name in COMPATIBLE_METHODS["grad_cam"] else "anomaly_map"
    
    if model_name not in COMPATIBLE_METHODS.get(method, set()):
        return {"status": "incompatible", "message": f"{method} is not compatible with {model_name}."}
    
    # ... dispatch to actual implementation
```

## Grad-CAM Implementation (already partially coded in ml/image/grad_cam.py)

```python
class GradCAM:
    def __init__(self, model, target_layer):
        # Register forward hook → save activations
        # Register backward hook → save gradients
    
    def generate(self, input_tensor, target_class=None) → np.ndarray:
        output = self.model(input_tensor)
        target_class = target_class or output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, target_class].backward()
        
        weights = self.gradients.mean(dim=(2,3), keepdim=True)  # GAP
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear')
        return normalize_to_01(cam.squeeze().cpu().numpy())
```

## SHAP for Sensor Models

```python
def explain_sensor_shap(model, X_test, feature_names, model_type):
    import shap  # lazy
    
    if model_type in ("isolation_forest", "random_forest"):
        explainer = shap.TreeExplainer(model.model)
        shap_values = explainer.shap_values(X_test)
    elif model_type == "autoencoder":
        background = X_test[:min(50, len(X_test))]
        explainer = shap.KernelExplainer(model.predict_raw, background)
        shap_values = explainer.shap_values(X_test[:1], nsamples=50)
    
    return dict(zip(feature_names, shap_values[0] if isinstance(shap_values, list) else shap_values[0]))
```

## Token Attribution (Text)

```python
def explain_text_attribution(model, tokenizer, text, target_class):
    from captum.attr import LayerIntegratedGradients  # lazy
    
    inputs = tokenizer(text, return_tensors="pt")
    lig = LayerIntegratedGradients(model, model.bert.embeddings)
    attributions = lig.attribute(inputs["input_ids"], target=target_class, n_steps=50)
    
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    scores = attributions[0].sum(-1).detach().numpy()
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    
    return [{"token": t, "attribution": float(s)} for t, s in zip(tokens, scores)]
```

## GNNExplainer

```python
def explain_graph_node(model, data, node_idx):
    from torch_geometric.explain import Explainer, GNNExplainer  # lazy
    
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=100),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type='object',
        model_config=dict(mode='multiclass_classification', task_level='node'),
    )
    explanation = explainer(data.x, data.edge_index, index=node_idx)
    return {
        "node_mask": explanation.node_mask.detach().numpy().tolist(),
        "edge_mask": explanation.edge_mask.detach().numpy().tolist(),
        "important_nodes": [i for i, m in enumerate(explanation.node_mask) if m.max() > 0.5],
        "important_edges": [i for i, m in enumerate(explanation.edge_mask) if m > 0.5],
    }
```
