"""CNN Classifier: supervised defect classification using transfer learning.

Uses a pretrained ResNet/EfficientNet backbone with a custom classification head.
Fine-tuned on labeled defect images when labels are available.
"""

import torch
import torch.nn as nn
from torchvision import models
import numpy as np
from typing import Optional
import logging

logger = logging.getLogger("industrial_ai.image.cnn")


class CNNClassifier:
    """Supervised CNN classifier for defect classification.

    Supports: ResNet18, ResNet50, EfficientNet-B0.
    Transfer learning: pretrained backbone + trainable classification head.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        n_classes: int = 2,
        device: str = "auto",
        pretrained: bool = True,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.backbone_name = backbone
        self.n_classes = n_classes

        self.model = self._build_model(backbone, n_classes, pretrained)
        self.model = self.model.to(self.device)

        # For Grad-CAM: store the target layer
        self.target_layer = self._get_target_layer()

    def _build_model(self, backbone: str, n_classes: int, pretrained: bool) -> nn.Module:
        """Build a classification model with a custom head."""
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, n_classes)
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, n_classes)
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_b0(weights=weights)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, n_classes),
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        return model

    def _get_target_layer(self) -> nn.Module:
        """Get the last convolutional layer for Grad-CAM."""
        if self.backbone_name in ("resnet18", "resnet50"):
            return self.model.layer4[-1]
        elif self.backbone_name == "efficientnet_b0":
            return self.model.features[-1]
        return None

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        epochs: int = 20,
        lr: float = 1e-3,
    ) -> dict:
        """Fine-tune the classifier on labeled images.

        Returns:
            history: {epoch, train_loss, train_acc, val_loss, val_acc}
        """
        self.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        history = []

        for epoch in range(epochs):
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()

            train_acc = train_correct / max(train_total, 1)

            val_acc = 0.0
            val_loss = 0.0
            if val_loader:
                val_acc, val_loss = self._evaluate(val_loader, criterion)

            epoch_data = {
                "epoch": epoch + 1,
                "train_loss": train_loss / max(len(train_loader), 1),
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            history.append(epoch_data)
            logger.info(f"Epoch {epoch+1}/{epochs}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        return {"history": history}

    @torch.no_grad()
    def _evaluate(self, loader, criterion) -> tuple[float, float]:
        """Evaluate on validation/test data."""
        self.model.eval()
        correct = 0
        total = 0
        loss_sum = 0.0

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss_sum += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        self.model.train()
        return correct / max(total, 1), loss_sum / max(len(loader), 1)

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Predict class probabilities and labels.

        Args:
            images: (B, 3, H, W) tensor

        Returns:
            probabilities: (B, n_classes) array
            predictions: (B,) array of predicted class indices
        """
        self.model.eval()
        images = images.to(self.device)
        outputs = self.model(images)
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        predictions = np.argmax(probabilities, axis=1)
        return probabilities, predictions

    @torch.no_grad()
    def predict_with_features(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict and also return feature embeddings.

        Returns:
            probabilities, predictions, embeddings (B, feature_dim)
        """
        self.model.eval()
        images = images.to(self.device)

        # Get features from penultimate layer
        if self.backbone_name in ("resnet18", "resnet50"):
            features = self.model(images)  # forward through full model
            # For embeddings, we need the penultimate layer
            # Re-run with feature extraction
            x = self.model.conv1(images)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
            x = self.model.avgpool(x)
            embeddings = torch.flatten(x, 1).cpu().numpy()
        else:
            # Fallback: use output as features
            outputs = self.model(images)
            embeddings = outputs.cpu().numpy()

        probabilities, predictions = self.predict(images.cpu())
        return probabilities, predictions, embeddings

    def save(self, path: str) -> None:
        """Save model weights."""
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        logger.info(f"Model loaded from {path}")
