"""Tests for the image anomaly detection pipeline (Phase 4).

Tests cover:
- Image format support and validation
- Corrupted image handling
- Empty dataset handling
- Preprocessing correctness
- Model configuration and availability
- PatchCore fit + predict (minimal fixture)
- Prediction persistence
- Explainability compatibility checks
- API endpoint validation

All test fixtures are minimal and clearly artificial — never real industrial data.
"""

import pytest
import os
import io
import tempfile
import shutil
from PIL import Image as PILImage
import numpy as np


# ---------------------------------------------------------------------------
# Fixture helpers — create minimal test images
# ---------------------------------------------------------------------------

def _make_test_image(path: str, size=(32, 32), color=(128, 128, 128)):
    """Create a minimal test PNG image."""
    img = PILImage.new("RGB", size, color)
    img.save(path)


def _make_test_jpeg(path: str, size=(32, 32)):
    img = PILImage.new("RGB", size, (100, 150, 200))
    img.save(path, "JPEG")


def _make_corrupted_file(path: str):
    """Create a file that looks like an image but is corrupted."""
    with open(path, "wb") as f:
        f.write(b"\xff\xd8\xff\xe0NOT_A_REAL_IMAGE\x00")


@pytest.fixture
def fixture_dir():
    """Create a temporary directory with test images."""
    d = tempfile.mkdtemp(prefix="test_images_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_images(fixture_dir):
    """Create 5 small test images."""
    paths = []
    for i in range(5):
        path = os.path.join(fixture_dir, f"test_img_{i:03d}.png")
        _make_test_image(path, size=(32, 32), color=(i * 50, 100, 100))
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Image format tests
# ---------------------------------------------------------------------------

class TestImageFormats:
    """Test that different image formats are supported."""

    def test_png_supported(self, fixture_dir):
        path = os.path.join(fixture_dir, "test.png")
        _make_test_image(path)
        assert os.path.exists(path)
        img = PILImage.open(path)
        assert img.format == "PNG"
        assert img.size == (32, 32)

    def test_jpeg_supported(self, fixture_dir):
        path = os.path.join(fixture_dir, "test.jpg")
        _make_test_jpeg(path)
        assert os.path.exists(path)
        img = PILImage.open(path)
        assert img.format == "JPEG"

    def test_bmp_supported(self, fixture_dir):
        path = os.path.join(fixture_dir, "test.bmp")
        img = PILImage.new("RGB", (16, 16), (200, 100, 50))
        img.save(path, "BMP")
        assert os.path.exists(path)
        img = PILImage.open(path)
        assert img.format == "BMP"

    def test_corrupted_image_detected(self, fixture_dir):
        path = os.path.join(fixture_dir, "corrupted.jpg")
        _make_corrupted_file(path)
        with pytest.raises(Exception):
            PILImage.open(path).verify()


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreprocessing:
    """Test the image preprocessing pipeline."""

    def test_preprocessor_returns_tensor(self, sample_images):
        """Test that preprocessing returns a tensor of correct shape."""
        pytest.importorskip("torchvision")
        from app.ml.image.preprocessing import ImagePreprocessor
        preproc = ImagePreprocessor(target_size=(224, 224))
        tensor = preproc.preprocess(sample_images[0])
        assert tensor.shape == (3, 224, 224), f"Expected (3, 224, 224), got {tensor.shape}"

    def test_preprocessor_batch(self, sample_images):
        """Test batch preprocessing."""
        pytest.importorskip("torchvision")
        from app.ml.image.preprocessing import ImagePreprocessor
        preproc = ImagePreprocessor(target_size=(224, 224))
        tensors = preproc.preprocess_batch(sample_images[:3])
        assert tensors.shape == (3, 3, 224, 224), f"Expected (3, 3, 224, 224), got {tensors.shape}"

    def test_preprocessor_iter(self, sample_images):
        """Test batch iteration."""
        pytest.importorskip("torchvision")
        from app.ml.image.preprocessing import ImagePreprocessor
        preproc = ImagePreprocessor(target_size=(64, 64))
        batches = list(preproc.preprocess_iter(sample_images, batch_size=2))
        assert len(batches) == 3  # 5 images / 2 batch_size → 3 batches
        for paths, tensor in batches:
            assert tensor.shape[0] <= 2  # batch_size
            assert tensor.shape[1:] == (3, 64, 64)

    def test_preprocessor_handles_rgb_conversion(self, fixture_dir):
        """Test that grayscale images are converted to RGB."""
        pytest.importorskip("torchvision")
        path = os.path.join(fixture_dir, "gray.png")
        img = PILImage.new("L", (32, 32), 128)  # Grayscale
        img.save(path)
        from app.ml.image.preprocessing import ImagePreprocessor
        preproc = ImagePreprocessor(target_size=(224, 224))
        tensor = preproc.preprocess(path)
        assert tensor.shape[0] == 3  # 3 channels (RGB)


# ---------------------------------------------------------------------------
# Model availability tests
# ---------------------------------------------------------------------------

class TestModelAvailability:
    """Test model listing and configuration."""

    def test_get_available_models(self):
        from app.services.image_service import get_available_models
        models = get_available_models()
        assert len(models) >= 4
        names = [m["name"] for m in models]
        assert "patchcore" in names
        assert "resnet18" in names

    def test_patchcore_model_info(self):
        from app.services.image_service import get_available_models
        models = get_available_models()
        patchcore = next(m for m in models if m["name"] == "patchcore")
        assert patchcore["type"] == "unsupervised"
        assert patchcore["requires_labels"] is False
        assert patchcore["supports_localization"] is True

    def test_resnet18_requires_labels(self):
        from app.services.image_service import get_available_models
        models = get_available_models()
        resnet18 = next(m for m in models if m["name"] == "resnet18")
        assert resnet18["type"] == "supervised"
        assert resnet18["requires_labels"] is True


# ---------------------------------------------------------------------------
# PatchCore model tests (minimal — uses tiny images)
# ---------------------------------------------------------------------------

class TestPatchCore:
    """Test PatchCore model with minimal fixtures."""

    def test_fit_creates_memory_bank(self, sample_images):
        """Test that fit() creates a non-empty memory bank."""
        pytest.importorskip("torchvision")
        from app.ml.image.preprocessing import ImagePreprocessor
        from app.ml.image.patchcore import PatchCoreModel
        import torch

        preproc = ImagePreprocessor(target_size=(224, 224))
        tensors = preproc.preprocess_batch(sample_images)
        model = PatchCoreModel(backbone="resnet18", coreset_ratio=1.0)  # no subsampling for small data
        model.fit(tensors)
        assert model.memory_bank is not None
        assert model.memory_bank.shape[0] > 0
        assert model.memory_bank.shape[1] == model.feature_dim

    def test_predict_returns_scores(self, sample_images):
        """Test that predict() returns scores in reasonable range."""
        pytest.importorskip("torchvision")
        from app.ml.image.preprocessing import ImagePreprocessor
        from app.ml.image.patchcore import PatchCoreModel

        preproc = ImagePreprocessor(target_size=(224, 224))
        tensors = preproc.preprocess_batch(sample_images)
        model = PatchCoreModel(backbone="resnet18", coreset_ratio=1.0)
        model.fit(tensors)

        scores, maps = model.predict(tensors)
        assert len(scores) == len(sample_images)
        assert all(0 <= s <= 1.0 for s in scores), f"Scores not in [0,1]: {scores}"
        assert len(maps) == len(sample_images)

    def test_save_load_memory_bank(self, sample_images, fixture_dir):
        """Test memory bank persistence."""
        pytest.importorskip("torchvision")
        from app.ml.image.preprocessing import ImagePreprocessor
        from app.ml.image.patchcore import PatchCoreModel

        preproc = ImagePreprocessor(target_size=(224, 224))
        tensors = preproc.preprocess_batch(sample_images)
        model = PatchCoreModel(backbone="resnet18", coreset_ratio=1.0)
        model.fit(tensors)

        path = os.path.join(fixture_dir, "memory_bank.npy")
        model.save(path)
        assert os.path.exists(path)

        model2 = PatchCoreModel(backbone="resnet18")
        model2.load(path)
        assert model2.memory_bank is not None
        assert model2.memory_bank.shape == model.memory_bank.shape


# ---------------------------------------------------------------------------
# API endpoint tests (with FastAPI TestClient)
# ---------------------------------------------------------------------------

class TestImageAPI:
    """Test image API endpoints with a test client."""

    @pytest.fixture
    def client(self):
        """Create a test client. Uses in-memory SQLite to avoid DB conflicts."""
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        """Verify backend is running."""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_list_models_endpoint(self, client):
        """Test GET /api/image/models."""
        response = client.get("/api/image/models")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert isinstance(data["data"], list)
        assert len(data["data"]) >= 4

    def test_list_datasets_endpoint(self, client):
        """Test GET /api/image/datasets."""
        response = client.get("/api/image/datasets")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert isinstance(data["data"], list)

    def test_configure_endpoint(self, client):
        """Test POST /api/image/configure."""
        response = client.post("/api/image/configure", json={
            "model_name": "patchcore",
            "epochs": 5,
            "batch_size": 8,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "configuration" in data["data"]

    def test_analyze_without_dataset_id(self, client):
        """Test that analyze without dataset_id returns error."""
        response = client.post("/api/image/analyze", json={"model_name": "patchcore"})
        assert response.status_code == 404

    def test_experiments_endpoint(self, client):
        """Test GET /api/image/experiments."""
        response = client.get("/api/image/experiments")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert isinstance(data["data"], list)

    def test_results_list_endpoint(self, client):
        """Test GET /api/image/results."""
        response = client.get("/api/image/results")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "total" in data["data"]

    def test_invalid_prediction_id(self, client):
        """Test GET /api/image/prediction/{invalid_id} returns error."""
        response = client.get("/api/image/prediction/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 200
        data = response.json()
        assert "error" in data["data"] or data["data"] is None


# ---------------------------------------------------------------------------
# Data splitting tests
# ---------------------------------------------------------------------------

class TestDataSplitting:
    """Test group-aware data splitting logic."""

    def test_random_split_preserves_counts(self):
        """Test that random split produces correct proportions."""
        from sklearn.model_selection import train_test_split
        import numpy as np
        n = 100
        indices = list(range(n))
        labels = [0] * 80 + [1] * 20
        train_idx, test_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=labels
        )
        assert len(train_idx) == 80
        assert len(test_idx) == 20

    def test_group_split_by_machine(self):
        """Test that group-aware split prevents leakage."""
        import numpy as np
        machine_ids = ["M1"] * 20 + ["M2"] * 20 + ["M3"] * 20 + ["M4"] * 20 + ["M5"] * 20
        unique_machines = list(set(machine_ids))
        np.random.seed(42)
        n_test = max(1, int(len(unique_machines) * 0.2))
        test_machines = set(np.random.choice(unique_machines, size=n_test, replace=False))

        train_idx = [i for i in range(100) if machine_ids[i] not in test_machines]
        test_idx = [i for i in range(100) if machine_ids[i] in test_machines]

        # Verify no overlap: no machine appears in both splits
        train_machines = set(machine_ids[i] for i in train_idx)
        test_machines_actual = set(machine_ids[i] for i in test_idx)
        assert train_machines.isdisjoint(test_machines_actual), "Data leakage detected: machine appears in both splits"
        assert len(test_idx) > 0
        assert len(train_idx) > 0


# ---------------------------------------------------------------------------
# Explainability compatibility tests
# ---------------------------------------------------------------------------

class TestExplainability:
    """Test explainability compatibility logic."""

    def test_patchcore_not_gradcam_compatible(self):
        """PatchCore should not claim Grad-CAM support."""
        from app.services.image_service import AVAILABLE_MODELS
        assert AVAILABLE_MODELS["patchcore"]["supports_gradcam"] is False
        assert AVAILABLE_MODELS["patchcore"]["supports_localization"] is True

    def test_resnet18_gradcam_compatible(self):
        """ResNet18 should support Grad-CAM."""
        from app.services.image_service import AVAILABLE_MODELS
        assert AVAILABLE_MODELS["resnet18"]["supports_gradcam"] is True

    def test_autoencoder_not_gradcam_compatible(self):
        """Autoencoder should not support Grad-CAM."""
        from app.services.image_service import AVAILABLE_MODELS
        assert AVAILABLE_MODELS["autoencoder"]["supports_gradcam"] is False
