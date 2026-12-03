"""Image preprocessing: resize, normalize, batch loading.

Note: torchvision and PIL are imported lazily to allow the server to start
without the full ML stack installed. Analysis will fail gracefully if deps are missing.
"""

import logging
from typing import Iterator

logger = logging.getLogger("industrial_ai.image")


def _get_transform(target_size: tuple, normalize: bool = True):
    """Lazily build the transform pipeline (requires torchvision)."""
    from torchvision import transforms

    transform_list = [
        transforms.Resize(target_size),
        transforms.ToTensor(),
    ]
    if normalize:
        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )
    return transforms.Compose(transform_list)


class ImagePreprocessor:
    """Preprocess images for model input: resize, normalize, convert to tensor."""

    def __init__(self, target_size: tuple = (224, 224), normalize: bool = True):
        self.transform = _get_transform(target_size, normalize)
        self.target_size = target_size

    def preprocess(self, image_path: str):
        """Load and preprocess a single image."""
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        return self.transform(img)

    def preprocess_batch(self, image_paths: list[str]):
        """Load and preprocess a batch of images."""
        import torch

        tensors = [self.preprocess(p) for p in image_paths]
        return torch.stack(tensors)

    def preprocess_iter(
        self, image_paths: list[str], batch_size: int = 32
    ) -> Iterator:
        """Iterate over images in batches, yielding (paths, tensor_batch)."""
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            batch_tensor = self.preprocess_batch(batch_paths)
            yield batch_paths, batch_tensor
