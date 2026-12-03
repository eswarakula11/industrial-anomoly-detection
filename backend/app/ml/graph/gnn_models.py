"""GNN model architectures for industrial root-cause analysis.

Three architectures are provided, all with lazy PyTorch Geometric imports:
  - GCNModel       : Graph Convolutional Network (simple, interpretable)
  - GraphSAGEModel : GraphSAGE (inductive, neighbourhood sampling)
  - GATModel       : Graph Attention Network (attention weights for interpretation)

All models share the same interface:
    __init__(in_channels, hidden_channels, out_channels, **kwargs)
    forward(x, edge_index) -> Tensor[n_nodes, out_channels]

Scientific notes:
  - These models produce node embeddings / classification logits.
  - A node classification score is NOT a root-cause probability without calibration.
  - Attention weights in GAT describe aggregation, not causal explanation.
  - Models are only trained when sufficient valid labels exist.
"""

import logging
from typing import Optional

logger = logging.getLogger("industrial_ai.gnn_models")


# ---------------------------------------------------------------------------
# Architecture selection helper
# ---------------------------------------------------------------------------

AVAILABLE_ARCHITECTURES = {
    "gcn": {
        "name": "GCN",
        "description": "Graph Convolutional Network. Simple and interpretable. Best for homogeneous graphs with well-defined node types.",
        "supports_training": True,
        "requires_labels": True,
        "min_nodes": 10,
        "paper": "Kipf & Welling (2017) Semi-Supervised Classification with GCNs",
    },
    "graphsage": {
        "name": "GraphSAGE",
        "description": "Graph Sample and Aggregate. Inductive learning; works well on evolving graphs and larger neighbourhoods.",
        "supports_training": True,
        "requires_labels": True,
        "min_nodes": 10,
        "paper": "Hamilton et al. (2017) Inductive Representation Learning on Large Graphs",
    },
    "gat": {
        "name": "GAT",
        "description": "Graph Attention Network. Soft attention weights over neighbours. Useful when relationships have varying importance.",
        "supports_training": True,
        "requires_labels": True,
        "min_nodes": 10,
        "paper": "Veličković et al. (2018) Graph Attention Networks",
    },
    "exploratory": {
        "name": "Exploratory Baseline",
        "description": "Graph heuristic ranking: 0.4×anomaly_proximity + 0.3×degree_centrality + 0.3×aggregated_anomaly_score. No labels needed.",
        "supports_training": False,
        "requires_labels": False,
        "min_nodes": 1,
        "paper": "N/A — domain heuristic baseline",
    },
}


def get_model_info(model_name: str) -> dict:
    """Return architecture metadata for a given model name."""
    return AVAILABLE_ARCHITECTURES.get(model_name, {})


def list_architectures() -> list[dict]:
    """Return info about all available GNN architectures."""
    return [{"id": k, **v} for k, v in AVAILABLE_ARCHITECTURES.items()]


# ---------------------------------------------------------------------------
# GCN Model
# ---------------------------------------------------------------------------

class GCNModel:
    """Graph Convolutional Network for node classification.

    Architecture: GCNConv(in→hidden) → ReLU → Dropout → GCNConv(hidden→out)

    Appropriate when:
    - Graph has ≥10 nodes and ≥10 labelled examples
    - Node features are available (type encoding, scores)
    - Graph structure is relatively stable
    - Interpretability is prioritised over flexibility
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ):
        try:
            import torch
            import torch.nn as nn
            from torch_geometric.nn import GCNConv
        except ImportError as e:
            raise ImportError(
                "GCN requires torch and torch_geometric. "
                f"Install with: pip install torch torch-geometric. Error: {e}"
            )

        import torch.nn as nn

        class _GCN(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, out_channels)
                self.dropout = nn.Dropout(p=dropout)

            def forward(self, x, edge_index):
                import torch.nn.functional as F
                x = F.relu(self.conv1(x, edge_index))
                x = self.dropout(x)
                return self.conv2(x, edge_index)

        self._model = _GCN()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

    @property
    def model(self):
        return self._model

    def forward(self, x, edge_index):
        return self._model(x, edge_index)

    def parameters(self):
        return self._model.parameters()

    def train(self, mode=True):
        self._model.train(mode)
        return self

    def eval(self):
        self._model.eval()
        return self

    def state_dict(self):
        return self._model.state_dict()

    def load_state_dict(self, state_dict):
        self._model.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# GraphSAGE Model
# ---------------------------------------------------------------------------

class GraphSAGEModel:
    """GraphSAGE for inductive node classification.

    Architecture: SAGEConv(in→hidden) → ReLU → Dropout → SAGEConv(hidden→out)

    Appropriate when:
    - Graph is large or new nodes appear frequently
    - Neighbourhood sampling is needed for scalability
    - Inductive generalisation is desired
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
        aggr: str = "mean",
    ):
        try:
            import torch.nn as nn
            from torch_geometric.nn import SAGEConv
        except ImportError as e:
            raise ImportError(
                f"GraphSAGE requires torch and torch_geometric. Error: {e}"
            )

        import torch.nn as nn

        class _SAGE(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggr)
                self.conv2 = SAGEConv(hidden_channels, out_channels, aggr=aggr)
                self.dropout = nn.Dropout(p=dropout)

            def forward(self, x, edge_index):
                import torch.nn.functional as F
                x = F.relu(self.conv1(x, edge_index))
                x = self.dropout(x)
                return self.conv2(x, edge_index)

        self._model = _SAGE()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

    @property
    def model(self):
        return self._model

    def forward(self, x, edge_index):
        return self._model(x, edge_index)

    def parameters(self):
        return self._model.parameters()

    def train(self, mode=True):
        self._model.train(mode)
        return self

    def eval(self):
        self._model.eval()
        return self

    def state_dict(self):
        return self._model.state_dict()

    def load_state_dict(self, state_dict):
        self._model.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# GAT Model
# ---------------------------------------------------------------------------

class GATModel:
    """Graph Attention Network for node classification.

    Architecture: GATConv(in→hidden, heads=num_heads) → ELU → Dropout → GATConv(hidden→out)

    Appropriate when:
    - Relationship importance varies significantly across neighbours
    - Attention weight inspection is desired
    - Graph has heterogeneous relationship types

    Note: Attention weights describe aggregation weighting, NOT causal explanations.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int = 4,
        dropout: float = 0.6,
    ):
        try:
            import torch.nn as nn
            from torch_geometric.nn import GATConv
        except ImportError as e:
            raise ImportError(
                f"GAT requires torch and torch_geometric. Error: {e}"
            )

        import torch.nn as nn

        class _GAT(nn.Module):
            def __init__(self):
                super().__init__()
                # First layer: multi-head attention → concat → hidden*heads dims
                self.conv1 = GATConv(in_channels, hidden_channels, heads=num_heads, dropout=dropout)
                # Second layer: single head → out_channels
                self.conv2 = GATConv(hidden_channels * num_heads, out_channels, heads=1,
                                     concat=False, dropout=dropout)
                self.dropout = nn.Dropout(p=dropout)

            def forward(self, x, edge_index):
                import torch.nn.functional as F
                x = F.elu(self.conv1(x, edge_index))
                x = self.dropout(x)
                return self.conv2(x, edge_index)

        self._model = _GAT()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_heads = num_heads

    @property
    def model(self):
        return self._model

    def forward(self, x, edge_index):
        return self._model(x, edge_index)

    def parameters(self):
        return self._model.parameters()

    def train(self, mode=True):
        self._model.train(mode)
        return self

    def eval(self):
        self._model.eval()
        return self

    def state_dict(self):
        return self._model.state_dict()

    def load_state_dict(self, state_dict):
        self._model.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(
    model_name: str,
    in_channels: int,
    hidden_channels: int = 64,
    out_channels: int = 2,
    **kwargs,
):
    """Build a GNN model by name.

    Returns the model instance or raises ImportError if dependencies missing.
    """
    name = model_name.lower().strip()
    if name in ("gcn", "graph_convolutional_network"):
        return GCNModel(in_channels, hidden_channels, out_channels,
                        dropout=kwargs.get("dropout", 0.5))
    elif name in ("graphsage", "sage", "graph_sage"):
        return GraphSAGEModel(in_channels, hidden_channels, out_channels,
                              dropout=kwargs.get("dropout", 0.5),
                              aggr=kwargs.get("aggr", "mean"))
    elif name in ("gat", "graph_attention"):
        return GATModel(in_channels, hidden_channels, out_channels,
                        num_heads=kwargs.get("num_heads", 4),
                        dropout=kwargs.get("dropout", 0.6))
    else:
        raise ValueError(
            f"Unknown model name '{model_name}'. "
            f"Available: gcn, graphsage, gat, exploratory"
        )
