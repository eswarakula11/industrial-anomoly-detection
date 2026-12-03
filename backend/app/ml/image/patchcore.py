"""PatchCore: unsupervised anomaly detection using a memory bank of normal features.

References: Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (2022)
Simplified implementation: ResNet18 feature extractor + coreset memory bank + k-NN scoring.
"""

import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from typing import Optional
import logging

logger = logging.getLogger("industrial_ai.image.patchcore")


class PatchCoreModel:
    """PatchCore anomaly detector.

    Workflow:
    1. Extract patch-level features from normal images using a pretrained CNN.
    2. Build a memory bank (coreset subsampled for efficiency).
    3. At inference: compute k-NN distance from test features to memory bank.
    4. Anomaly score = max distance (higher = more anomalous).
    5. Anomaly map = reshape per-patch distances to spatial grid for localization.
    """

    def __init__(self, backbone: str = "resnet18", coreset_ratio: float = 0.1, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.backbone_name = backbone
        self.coreset_ratio = coreset_ratio
        self.memory_bank = None  # np.ndarray (n_patches, feature_dim)
        self.feature_extractor = self._build_feature_extractor(backbone)
        self.feature_dim = None
        self.patch_size = None

    def _build_feature_extractor(self, backbone: str) -> nn.Module:
        """Build a CNN feature extractor from a pretrained backbone."""
        if backbone == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            # Use layer2 output (512-dim features, 14x14 spatial for 224 input)
            self.feature_dim = 512
            self.spatial_size = 14
            layers = list(model.children())[:5]  # up to layer2
        elif backbone == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.feature_dim = 1024
            self.spatial_size = 14
            layers = list(model.children())[:5]
        elif backbone == "efficientnet_b0":
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            self.feature_dim = 320
            self.spatial_size = 7
            # EfficientNet features: use features layer output
            layers = [model.features[:3]]
        else:
            # Default to resnet18
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.feature_dim = 512
            self.spatial_size = 14
            layers = list(model.children())[:5]

        extractor = nn.Sequential(*layers) if isinstance(layers, list) else layers
        extractor = extractor.to(self.device)
        extractor.eval()
        return extractor

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract patch-level features from a batch of images.

        Args:
            images: (B, 3, H, W) tensor

        Returns:
            features: (B, n_patches, feature_dim) tensor
        """
        images = images.to(self.device)
        features = self.feature_extractor(images)  # (B, C, H', W')
        B, C, H, W = features.shape
        # Reshape to (B, H*W, C) — each spatial location is a "patch"
        features = features.permute(0, 2, 3, 1).reshape(B, H * W, C)
        return features

    def fit(self, normal_images: torch.Tensor) -> None:
        """Build memory bank from normal images.

        Args:
            normal_images: (N, 3, H, W) tensor of normal images
        """
        logger.info(f"Building PatchCore memory bank from {len(normal_images)} normal images...")

        all_features = []
        batch_size = 32
        for i in range(0, len(normal_images), batch_size):
            batch = normal_images[i : i + batch_size]
            features = self.extract_features(batch)  # (B, n_patches, C)
            all_features.append(features.reshape(-1, self.feature_dim).cpu().numpy())

        all_features = np.concatenate(all_features, axis=0)
        logger.info(f"Total patches extracted: {all_features.shape[0]}")

        # Coreset subsampling: randomly sample a fraction of patches
        n_samples = max(1, int(all_features.shape[0] * self.coreset_ratio))
        if all_features.shape[0] > n_samples:
            indices = np.random.RandomState(42).choice(
                all_features.shape[0], size=n_samples, replace=False
            )
            self.memory_bank = all_features[indices]
        else:
            self.memory_bank = all_features

        logger.info(f"Memory bank size: {self.memory_bank.shape}")

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, list[np.ndarray]]:
        """Predict anomaly scores and maps for a batch of images.

        Args:
            images: (B, 3, H, W) tensor

        Returns:
            scores: (B,) array of anomaly scores (higher = more anomalous)
            anomaly_maps: list of (H', W') arrays showing per-patch anomaly
        """
        features = self.extract_features(images)  # (B, n_patches, C)
        B = features.shape[0]
        scores = np.zeros(B)
        anomaly_maps = []

        for b in range(B):
            patch_features = features[b].cpu().numpy()  # (n_patches, C)
            # k-NN distance to memory bank (k=1 for simplicity)
            # Using numpy for distance computation (works without sklearn)
            distances = self._knn_distances(patch_features, k=1)
            scores[b] = float(np.max(distances))
            # Reshape to spatial map for localization
            anomaly_map = distances.reshape(self.spatial_size, self.spatial_size)
            anomaly_maps.append(anomaly_map)

        # Normalize scores to [0, 1]
        if scores.max() > 0:
            scores = scores / scores.max()

        return scores, anomaly_maps

    def _knn_distances(self, query: np.ndarray, k: int = 1) -> np.ndarray:
        """Compute k-NN distances from query points to memory bank.

        Args:
            query: (n_query, feature_dim) array
            k: number of neighbors

        Returns:
            distances: (n_query,) array of distances to nearest neighbor
        """
        if self.memory_bank is None:
            raise ValueError("Memory bank not built. Call fit() first.")

        # Compute pairwise distances (memory efficient for moderate sizes)
        # dist = ||q - m||^2 = ||q||^2 + ||m||^2 - 2*q.m
        query_sq = np.sum(query**2, axis=1, keepdims=True)  # (n_query, 1)
        bank_sq = np.sum(self.memory_bank**2, axis=1, keepdims=True).T  # (1, n_bank)
        cross = query @ self.memory_bank.T  # (n_query, n_bank)
        dists = np.maximum(query_sq + bank_sq - 2 * cross, 0)  # (n_query, n_bank)
        # Take k-th smallest distance
        if k == 1:
            return np.sqrt(np.min(dists, axis=1))
        else:
            # k-th smallest
            partitioned = np.partition(dists, k - 1, axis=1)
            return np.sqrt(partitioned[:, k - 1])

    def save(self, path: str) -> None:
        """Save memory bank to file."""
        np.save(path, self.memory_bank)
        logger.info(f"Memory bank saved to {path}")

    def load(self, path: str) -> None:
        """Load memory bank from file."""
        self.memory_bank = np.load(path)
        logger.info(f"Memory bank loaded from {path}: {self.memory_bank.shape}")
