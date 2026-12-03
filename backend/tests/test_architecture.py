"""Focused tests for model architecture visualization extraction."""

from app.services.architecture_service import get_model_architecture


class _DB:
    def query(self, *args, **kwargs):
        return _Query()


class _Query:
    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return None


def test_isolation_forest_is_processing_pipeline_not_neural_network():
    result = get_model_architecture(_DB(), "isolation_forest")
    assert result["framework"] == "scikit-learn"
    assert result["model_name"] == "isolation_forest"
    assert result["parameter_count"] is None
    assert "SensorInput" in [layer["type"] for layer in result["layers"]]


def test_gcn_architecture_has_graph_layers():
    result = get_model_architecture(_DB(), "gcn")
    assert result["framework"] == "PyTorch Geometric"
    assert result["model_type"] == "gnn"
    assert any("GCNConv" in layer["type"] for layer in result["layers"])


def test_text_architecture_has_tokenization_and_embedding():
    result = get_model_architecture(_DB(), "all-MiniLM-L6-v2")
    assert result["model_type"] == "text"
    types = [layer["type"] for layer in result["layers"]]
    assert "SubwordTokenizer" in types
    assert "DenseEmbedding" in types


def test_multimodal_architecture_has_three_branches():
    result = get_model_architecture(_DB(), "multimodal_fusion")
    types = [layer["type"] for layer in result["layers"]]
    assert "ImageEvidenceBranch" in types
    assert "SensorEvidenceBranch" in types
    assert "TextEvidenceBranch" in types


def test_exploratory_gnn_is_not_neural_network():
    result = get_model_architecture(_DB(), "exploratory")
    assert result["framework"] == "Heuristic"
    assert result["parameter_count"] == 0
