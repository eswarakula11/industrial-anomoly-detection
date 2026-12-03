# Design — Image Anomaly Detection

## Processing Pipeline

```
Dataset (image files or tabular with image_path column)
  │
  ▼
ImagePreprocessor
  resize(224×224), RGB, normalize(ImageNet)
  │
  ▼
Model Selection
  ├── PatchCore (no labels): fit() on all images → memory bank
  │     predict() → anomaly_score, anomaly_map (14×14 → upsampled)
  └── CNNClassifier (labels): fine-tune ResNet18 head
        predict() → class probabilities, predicted_class
        Grad-CAM → heatmap overlay
  │
  ▼
Store Anomaly rows (source_record_id, score, prediction, localization_path)
  │
  ▼
Return { analysis_id, n_processed, n_anomalies, status }
```

## Module Structure

### `app/ml/image/preprocessing.py`
```python
class ImagePreprocessor:
    def __init__(self, target_size=(224,224), normalize=True)
    def preprocess(image_path: str) → torch.Tensor  # shape (3, H, W)
    def preprocess_batch(paths: list[str]) → torch.Tensor  # (B, 3, H, W)
    def preprocess_iter(paths, batch_size=32) → Iterator[(paths_batch, tensor_batch)]
```

### `app/ml/image/patchcore.py`
```python
class PatchCoreModel:
    backbone: str = "resnet18"
    coreset_ratio: float = 0.1
    memory_bank: np.ndarray | None  # shape (n_patches, 512)

    def fit(normal_images: Tensor) → None
    def predict(images: Tensor) → (scores: np.ndarray, anomaly_maps: list[np.ndarray])
    def _knn_distances(query: np.ndarray, k=1) → np.ndarray
    def save(path: str) → None
    def load(path: str) → None
```

### `app/ml/image/cnn_classifier.py`
```python
class CNNClassifier:
    backbone: str = "resnet18"
    n_classes: int = 2
    model: nn.Module  # pretrained + custom head

    def train(train_loader, val_loader=None, epochs=10, lr=1e-3) → history_dict
    def predict(images: Tensor) → (probabilities: np.ndarray, predictions: np.ndarray)
    def save(path: str) → None
    def load(path: str) → None
```

### `app/ml/image/grad_cam.py`
```python
class GradCAM:
    def __init__(model, target_layer)
    def generate(input_tensor, target_class=None) → np.ndarray  # (H, W), [0,1]
    def overlay(original_image, heatmap, alpha=0.4) → np.ndarray  # (H, W, 3) uint8
```

### `app/services/image_service.py`
```python
def run_image_analysis(db, dataset_id, model_name="patchcore", params=None) → dict
def generate_gradcam(db, model_path, image_path, target_class=None) → str  # overlay PNG path
def _save_anomaly_map(image_path, anomaly_map, analysis_id, idx) → str  # PNG path
```

## Key Implementation Details

### Lazy Imports
```python
def run_image_analysis(db, dataset_id, model_name, params):
    from app.ml.image.preprocessing import ImagePreprocessor  # lazy
    from app.ml.image.patchcore import PatchCoreModel          # lazy
    ...
```

### Batch Processing with Progress
```python
model_run.n_records_total = len(image_paths)
for batch_idx, (batch_paths, batch_tensor) in enumerate(preprocessor.preprocess_iter(image_paths, batch_size)):
    scores, anomaly_maps = model.predict(batch_tensor)
    # save Anomaly rows
    model_run.progress = (batch_idx * batch_size) / len(image_paths)
    db.commit()  # flush progress
```

### Handling tabular+image_path datasets
```python
image_path_col = next((m.column_name for m in mappings if m.role == "image_path"), None)
if image_path_col:
    df = pd.read_csv(data_file.filepath)
    for _, row in df.iterrows():
        img_path = os.path.join(upload_dir, row[image_path_col])
        if os.path.exists(img_path):
            image_paths.append(img_path)
```

## Database Schema (anomalies table)
```
id, source_type="image", source_record_id, analysis_id,
machine_id, prediction, anomaly_score, confidence, model_name,
localization_path, gradcam_path, verification_status="inferred",
source_file, timestamp, created_at
```
