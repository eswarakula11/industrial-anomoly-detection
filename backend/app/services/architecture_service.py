"""Safe model architecture extraction for visualization."""

from typing import Any, Optional


def _module_summary(module: Any) -> list[dict[str, Any]]:
    import torch.nn as nn

    layers: list[dict[str, Any]] = []
    for name, child in module.named_modules():
        if name == "" or len(list(child.children())) > 0:
            continue
        params = sum(p.numel() for p in child.parameters(recurse=False) if p.requires_grad)
        cfg: dict[str, Any] = {}
        for attr in ("in_features", "out_features", "in_channels", "out_channels", "hidden_size", "num_heads", "kernel_size", "stride", "padding", "p"):
            if hasattr(child, attr):
                value = getattr(child, attr)
                if isinstance(value, (int, float, bool, str, tuple, list)):
                    cfg[attr] = value
        layers.append({
            "name": name,
            "type": child.__class__.__name__,
            "configuration": cfg,
            "parameter_count": int(params),
            "activation": None,
        })
    return layers


def _torch_architecture(model: Any, model_id: str, name: str, model_type: str, status: str,
                        input_spec: dict, output_spec: dict, config: Optional[dict] = None) -> dict:
    layers = _module_summary(model)
    total_params = sum(p.numel() for p in getattr(model, "parameters", lambda: [])())
    return {
        "model_id": model_id,
        "model_name": name,
        "model_type": model_type,
        "framework": "PyTorch",
        "status": status,
        "input": input_spec,
        "output": output_spec,
        "layers": layers,
        "connections": [{"source": layers[i]["name"], "target": layers[i + 1]["name"]}
                        for i in range(max(0, len(layers) - 1))],
        "parameter_count": int(total_params),
        "configuration": config or {},
        "disclaimer": "Architecture visualization only; parameters and outputs do not imply learned usefulness.",
    }


def get_model_architecture(db, model_id: str) -> dict:
    """Resolve a model run ID or registered model name and safely inspect it."""
    from app.db.models.ml import ModelRun
    from app.db.id_helpers import validate_id

    run = None
    try:
        run_id = validate_id(model_id, "model_id")
        run = db.query(ModelRun).filter(ModelRun.id == run_id).first()
    except Exception:
        pass

    name = (run.model_name if run else model_id).lower().strip()
    model_type = run.model_type if run else "registered"
    status = run.status if run else "configured"
    config = dict(run.config or {}) if run and run.config else {}

    if name in ("isolation_forest", "one_class_svm", "random_forest"):
        return {
            "model_id": model_id,
            "model_name": name,
            "model_type": "sensor",
            "framework": "scikit-learn",
            "status": status,
            "input": {"name": "Sensor features", "shape": "[n_samples, n_features]", "features": config.get("feature_names", [])},
            "output": {"name": "Anomaly score and label", "shape": "[n_samples]"},
            "layers": [
                {"name": "input", "type": "SensorInput", "configuration": {}, "parameter_count": None, "activation": None},
                {"name": "preprocessing", "type": "ScalingAndWindowing", "configuration": {"window_size": config.get("window_size", 10)}, "parameter_count": None, "activation": None},
                {"name": "model", "type": name.replace("_", " ").title(), "configuration": config, "parameter_count": None, "activation": None},
                {"name": "output", "type": "AnomalyOutput", "configuration": {"contamination": config.get("contamination", 0.05)}, "parameter_count": None, "activation": None},
            ],
            "connections": [{"source": "input", "target": "preprocessing"}, {"source": "preprocessing", "target": "model"}, {"source": "model", "target": "output"}],
            "parameter_count": None,
            "configuration": config,
            "disclaimer": "This is a genuine scikit-learn processing pipeline, not a neural network.",
        }

    if name == "autoencoder":
        try:
            import torch
            from app.ml.sensor.detectors import AutoencoderDetector
            input_dim = int(config.get("input_dim", 16))
            detector = AutoencoderDetector(input_dim=input_dim)
            return _torch_architecture(detector.model, model_id, name, model_type, status,
                {"name": "Sensor features", "shape": f"[batch, {input_dim}]"},
                {"name": "Reconstruction and anomaly score", "shape": f"[batch, {input_dim}]"}, config)
        except Exception as exc:
            raise RuntimeError(f"Unable to inspect autoencoder: {exc}")

    if name in ("lstm", "gru"):
        try:
            import torch.nn as nn
            input_dim = int(config.get("input_dim", 1))
            hidden_dim = int(config.get("hidden_dim", 64))
            layers = 2
            class Sequential(nn.Module):
                def __init__(self):
                    super().__init__()
                    if name == "lstm":
                        self.sequence = nn.LSTM(input_dim, hidden_dim, layers, batch_first=True)
                    else:
                        self.sequence = nn.GRU(input_dim, hidden_dim, layers, batch_first=True)
                    self.fc = nn.Linear(hidden_dim, 1)
                    self.output_activation = nn.Sigmoid()
                def forward(self, x):
                    _, hidden = self.sequence(x)
                    state = hidden[-1] if name == "gru" else hidden[0][-1]
                    return self.output_activation(self.fc(state))
            model = Sequential()
            return _torch_architecture(model, model_id, name, model_type, status,
                {"name": "Temporal sensor window", "shape": f"[batch, window_size, {input_dim}]"},
                {"name": "Anomaly probability", "shape": "[batch, 1]"}, config)
        except Exception as exc:
            raise RuntimeError(f"Unable to inspect {name}: {exc}")

    if name in ("patchcore", "resnet18", "resnet50", "efficientnet_b0"):
        try:
            from app.ml.image.patchcore import PatchCoreModel
            backbone = "resnet18" if name == "patchcore" else name
            model = PatchCoreModel(backbone=backbone)
            architecture = _torch_architecture(model.feature_extractor, model_id, name, "image", status,
                {"name": "Industrial image", "shape": "[batch, 3, 224, 224]"},
                {"name": "Patch features and anomaly map", "shape": f"[batch, n_patches, {model.feature_dim}]"}, config)
            architecture["post_processing"] = ["Feature memory bank", "Coreset sampling", "k-NN distance", "Anomaly map"]
            return architecture
        except Exception as exc:
            return {
                "model_id": model_id, "model_name": name, "model_type": "image", "framework": "PyTorch",
                "status": status,
                "input": {"name": "Industrial image", "shape": "[batch, 3, 224, 224]"},
                "output": {"name": "Anomaly score and map", "shape": "[batch]"},
                "layers": [{"name": "input", "type": "ImageInput"}, {"name": "preprocessing", "type": "ResizeNormalize"}, {"name": "feature_extractor", "type": backbone}, {"name": "memory_bank", "type": "PatchMemoryBank"}, {"name": "output", "type": "kNNAnomalyScore"}],
                "connections": [{"source": "input", "target": "preprocessing"}, {"source": "preprocessing", "target": "feature_extractor"}, {"source": "feature_extractor", "target": "memory_bank"}, {"source": "memory_bank", "target": "output"}],
                "parameter_count": None, "configuration": config,
                "error": f"Installed model could not be introspected: {exc}",
                "disclaimer": "Feature-extractor pipeline shown from the registered PatchCore configuration.",
            }

    if name in ("gcn", "graphsage", "gat"):
        try:
            from app.ml.graph.gnn_models import create_gnn_model
            in_channels = int(config.get("in_channels", 16))
            hidden = int(config.get("hidden_channels", 64))
            out_channels = int(config.get("out_channels", 2))
            model = create_gnn_model(name, in_channels, hidden, out_channels,
                                     dropout=float(config.get("dropout", 0.5)))
            architecture = _torch_architecture(model.model, model_id, name, "gnn", status,
                {"name": "Graph nodes and edges", "shape": f"X=[n_nodes, {in_channels}], E=[2, n_edges]"},
                {"name": "Node/root-cause scores", "shape": f"[n_nodes, {out_channels}]"}, config)
            architecture["framework"] = "PyTorch Geometric"
            return architecture
        except Exception as exc:
            raise RuntimeError(f"Unable to inspect GNN: {exc}")

    if name in ("exploratory", "heuristic"):
        return {
            "model_id": model_id, "model_name": name, "model_type": "gnn", "framework": "Heuristic",
            "status": status,
            "input": {"name": "Knowledge graph", "shape": "nodes and directed edges"},
            "output": {"name": "Ranked root-cause candidates", "shape": "top-k list"},
            "layers": [{"name": "graph", "type": "GraphInput"}, {"name": "features", "type": "AnomalyProximityAndDegree"}, {"name": "ranking", "type": "WeightedHeuristic"}, {"name": "output", "type": "RankedCandidates"}],
            "connections": [{"source": "graph", "target": "features"}, {"source": "features", "target": "ranking"}, {"source": "ranking", "target": "output"}],
            "parameter_count": 0, "configuration": config,
            "disclaimer": "Exploratory ranking is a heuristic pipeline, not a neural network.",
        }

    if name in ("all-minilm-l6-v2", "sentence-transformer") or "miniLM" in name:
        return {
            "model_id": model_id, "model_name": name, "model_type": "text", "framework": "Sentence Transformers",
            "status": status,
            "input": {"name": "Maintenance text", "shape": "variable-length text"},
            "output": {"name": "384-dimensional embeddings", "shape": "[n_texts, 384]"},
            "layers": [{"name": "text", "type": "TextInput"}, {"name": "tokenizer", "type": "SubwordTokenizer"}, {"name": "transformer", "type": "MiniLMTransformer"}, {"name": "pooling", "type": "MeanPooling"}, {"name": "embeddings", "type": "DenseEmbedding", "configuration": {"dimension": 384}}],
            "connections": [{"source": "text", "target": "tokenizer"}, {"source": "tokenizer", "target": "transformer"}, {"source": "transformer", "target": "pooling"}, {"source": "pooling", "target": "embeddings"}],
            "parameter_count": None, "configuration": config,
            "disclaimer": "Architecture reflects the registered embedding model name; extracted entities also use rule-based and optional NER stages.",
        }

    if name in ("multimodal_fusion", "fusion", "evidence_level", "late_decision", "early_feature"):
        return {
            "model_id": model_id, "model_name": name, "model_type": "multimodal",
            "framework": "Implemented Fusion Pipeline", "status": status,
            "input": {"name": "Image, sensor, and text evidence", "shape": "three modality branches"},
            "output": {"name": "Matched evidence and fused assessment", "shape": "fusion_result[]"},
            "layers": [
                {"name": "image_branch", "type": "ImageEvidenceBranch", "configuration": {}, "parameter_count": None, "activation": None},
                {"name": "sensor_branch", "type": "SensorEvidenceBranch", "configuration": {}, "parameter_count": None, "activation": None},
                {"name": "text_branch", "type": "TextEvidenceBranch", "configuration": {}, "parameter_count": None, "activation": None},
                {"name": "matching", "type": "IdentifierOrTimestampMatching", "configuration": {"strategy": config.get("matching_strategy", "auto")}, "parameter_count": None, "activation": None},
                {"name": "fusion", "type": name.replace("_", " ").title(), "configuration": config, "parameter_count": None, "activation": None},
                {"name": "output", "type": "FusionResult", "configuration": {}, "parameter_count": None, "activation": None},
            ],
            "connections": [{"source": "image_branch", "target": "matching"}, {"source": "sensor_branch", "target": "matching"}, {"source": "text_branch", "target": "matching"}, {"source": "matching", "target": "fusion"}, {"source": "fusion", "target": "output"}],
            "parameter_count": None, "configuration": config,
            "disclaimer": "This is the implemented evidence-matching and fusion pipeline, not a jointly trained neural network.",
        }

    raise ValueError(f"Architecture unsupported or no model configured for '{model_id}'.")
