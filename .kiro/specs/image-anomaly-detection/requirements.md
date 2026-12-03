# Requirements — Image Anomaly Detection

## Overview
Detect anomalies in user-uploaded industrial images using PatchCore (unsupervised, default) or CNN classifier (supervised, when labels available). Generate anomaly scores, localization maps, and Grad-CAM explanations. All results carry source_record_id and verification_status="inferred".

## Current State
- Service file `app/services/image_service.py`: stub with lazy imports ⚠️
- ML modules `app/ml/image/`: preprocessing, patchcore, cnn_classifier, grad_cam — stubs with lazy imports ⚠️
- API endpoint `/api/image/analyze`: wired to service ⚠️
- Frontend page `ImageAnomalyDetection.tsx`: empty state ❌

## Requirements

### REQ-IMG-01: Supported Input
- Direct image files: JPG, JPEG, PNG, TIFF, BMP uploaded as a dataset.
- Tabular CSV/XLSX with image_path column: paths resolved relative to the upload directory.
- Both labeled (with defect_label column) and unlabeled images.

### REQ-IMG-02: Image Preprocessing
- Resize to 224×224 (configurable via `params.target_size`).
- Convert to RGB (3-channel).
- Normalize with ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225].
- Applied at inference time only — do not save preprocessed images.

### REQ-IMG-03: PatchCore (unsupervised, default when no labels)
- Backbone: pretrained ResNet18, hooks on `layer2` output (512-dim, 14×14 spatial).
- Memory bank: coreset subsample 10% of all extracted patches (configurable).
- Memory bank persisted to `uploads/models/{model_run_id}_patchcore.npy`.
- Inference: max L2 distance to memory bank → anomaly score normalized to [0,1].
- Anomaly map: per-patch distances reshaped to 14×14, bilinearly upsampled to original size.

### REQ-IMG-04: CNN Classifier (supervised, when defect_label column mapped)
- Backbone: ResNet18 pretrained on ImageNet.
- Fine-tune only the final fully-connected head.
- Training epochs: configurable via `params.epochs` (default 10).
- Output: class probabilities + predicted class label.
- Grad-CAM hooks on `model.layer4[-1]`.

### REQ-IMG-05: Anomaly Output
For each image record, store in `anomalies` table:
- `source_type` = "image"
- `source_record_id` = image filename or tabular row index
- `analysis_id` = model_run.id
- `prediction` = "normal" or "anomaly" (or defect class name if labeled)
- `anomaly_score` = float in [0,1]
- `model_name` = "patchcore" / "resnet18" / etc.
- `localization_path` = path to saved anomaly map PNG (if anomalous)
- `gradcam_path` = path to saved Grad-CAM overlay PNG (CNN only)
- `verification_status` = "inferred"

### REQ-IMG-06: Model Run Tracking
- Create ModelRun record before starting.
- Update `status`, `progress`, `n_records_processed` during batch processing.
- On error: set `status="failed"`, store `error_message`.
- On success: set `status="completed"`.

### REQ-IMG-07: API
| Method | Path | Description |
|--------|------|-------------|
| POST | /api/image/analyze | Start analysis (dataset_id, model_name, params) |
| GET | /api/image/results/{analysis_id} | Paginated results (page, page_size, filter) |
| GET | /api/image/results/{analysis_id}/{record_id} | Single record detail |
| POST | /api/image/explain | Generate Grad-CAM for one image |

### REQ-IMG-08: Frontend
- Model selector: patchcore / resnet18 / efficientnet_b0.
- Dataset selector (image datasets only).
- Run button with progress bar.
- Results grid: image thumbnails with anomaly score badge.
- Detail view: original image + anomaly map overlay + prediction + score + source_record_id.
- Empty state when no image datasets uploaded.

## Acceptance Criteria
- PatchCore runs on ≥1 uploaded image and produces an anomaly score.
- Anomaly scores are all in [0,1].
- Anomalous images have a localization PNG saved to disk.
- Every Anomaly row has source_record_id and verification_status="inferred".
- No anomaly score is fabricated — all come from actual model inference.
