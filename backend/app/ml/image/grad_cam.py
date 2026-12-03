"""Grad-CAM: Gradient-weighted Class Activation Mapping for CNN explanations.

Generates a heatmap showing which image regions influenced the model's prediction.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional
import logging

logger = logging.getLogger("industrial_ai.image.gradcam")


class GradCAM:
    """Grad-CAM explanation generator for CNN models.

    Usage:
        grad_cam = GradCAM(model, target_layer)
        heatmap = grad_cam.generate(input_tensor, target_class)
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap for the given input.

        Args:
            input_tensor: (1, 3, H, W) preprocessed image tensor
            target_class: class index to explain (uses predicted class if None)

        Returns:
            heatmap: (H, W) numpy array in [0, 1], same size as input
        """
        self.model.eval()
        # Forward pass
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass: gradient of target class score w.r.t. output
        self.model.zero_grad()
        output[0, target_class].backward()

        if self.gradients is None or self.activations is None:
            logger.warning("Grad-CAM: gradients or activations not captured")
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))

        # Global average pool the gradients → channel-wise weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)

        # Upsample to input size
        cam = F.interpolate(cam, size=(input_tensor.shape[2], input_tensor.shape[3]), mode="bilinear", align_corners=False)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def overlay(self, original_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """Overlay heatmap on original image.

        Args:
            original_image: (H, W, 3) uint8 array
            heatmap: (H, W) float array in [0, 1]
            alpha: heatmap transparency

        Returns:
            overlaid: (H, W, 3) uint8 array
        """
        import cv2

        # Resize heatmap to match image
        if heatmap.shape != original_image.shape[:2]:
            heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))

        # Apply colormap (jet)
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend
        overlaid = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        return overlaid
