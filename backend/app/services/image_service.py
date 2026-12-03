"""Image analysis service — orchestrates the image anomaly detection pipeline.

Coordinates preprocessing → model selection (PatchCore/CNN) → inference →
localization → result storage with full provenance.

All heavy ML imports are lazy so the server starts without PyTorch installed.
All DB queries use string-form IDs (GUID type stores VARCHAR(36)).
"""

import os
import uuid as _uuid
import logging
import numpy as np
from typing import Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.id_helpers import validate_id
from app.db.models.dataset import Dataset, DatasetFile, DatasetMapping
from app.db.models.records import ImageRecord
from app.db.models.analysis import Anomaly
from app.db.models.ml import ModelRun

logger = logging.getLogger("industrial_ai.image_service")


def run_image_analysis(
    db: Session,
    dataset_id: str,
    model_name: str = "patchcore",
    params: Optional[dict] = None,
) -> dict:
    """Run image anomaly detection on a dataset.

    Returns dict with analysis_id, n_processed, n_anomalies, status.
    """
    params = params or {}
    target_size = tuple(params.get("target_size", list(settings.ML_IMAGE_SIZE)))
    batch_size = int(params.get("batch_size", settings.ML_BATCH_SIZE))
    threshold = float(params.get("anomaly_threshold", 0.5))

    # Validate + normalise ID (raises NotFoundError if bad format)
    ds_id = validate_id(dataset_id, "dataset_id")

    # Create model run record
    model_run = ModelRun(
        model_name=model_name,
        model_type="image",
        task="anomaly_detection",
        dataset_ids=[ds_id],
        config={"target_size": list(target_size), "batch_size": batch_size, "threshold": threshold},
        status="running",
        progress=0.0,
    )
    db.add(model_run)
    db.flush()
    run_id = str(model_run.id)

    try:
        # --- Collect image paths ---
        dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
        if not dataset:
            raise ValueError(f"Dataset {ds_id} not found")

        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
        image_paths, source_ids, machine_ids = [], [], []

        for f in files:
            ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
            if ext in ("jpg", "jpeg", "png", "tiff", "bmp"):
                if os.path.exists(f.filepath):
                    image_paths.append(f.filepath)
                    source_ids.append(f.filename)
                    machine_ids.append(None)

        # Check for tabular files with image_path column
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
        image_path_col = next((m.column_name for m in mappings if m.role == "image_path"), None)
        machine_col = next((m.column_name for m in mappings if m.role == "machine_id"), None)

        if image_path_col:
            import pandas as pd
            for f in files:
                if f.filepath.endswith((".csv", ".xlsx", ".json")):
                    try:
                        df = pd.read_csv(f.filepath) if f.filepath.endswith(".csv") else pd.read_excel(f.filepath)
                        if image_path_col in df.columns:
                            upload_dir = os.path.dirname(f.filepath)
                            for idx, row in df.iterrows():
                                raw_path = str(row[image_path_col])
                                full = os.path.join(upload_dir, raw_path) if not os.path.isabs(raw_path) else raw_path
                                if os.path.exists(full):
                                    image_paths.append(full)
                                    source_ids.append(str(idx))
                                    machine_ids.append(str(row[machine_col]) if machine_col and machine_col in row.index else None)
                    except Exception as e:
                        logger.warning(f"Could not read tabular file {f.filename}: {e}")

        if not image_paths:
            model_run.status = "failed"
            model_run.error_message = "No image files found in dataset"
            db.commit()
            return {"analysis_id": run_id, "status": "failed", "error": "No image files found in dataset"}

        logger.info(f"Image analysis: {len(image_paths)} images, model={model_name}")
        model_run.n_records_total = len(image_paths)
        db.commit()

        # --- Lazy ML imports ---
        from app.ml.image.preprocessing import ImagePreprocessor
        from app.ml.image.patchcore import PatchCoreModel

        preprocessor = ImagePreprocessor(target_size=target_size)

        # --- PatchCore (unsupervised default) ---
        if model_name in ("patchcore", "resnet18", "resnet50", "efficientnet_b0"):
            backbone = "resnet18" if model_name == "patchcore" else model_name
            model = PatchCoreModel(backbone=backbone, device=settings.ML_DEVICE)

            # Fit on first min(100, N) images as "reference normal"
            fit_count = min(len(image_paths), 100)
            logger.info(f"Fitting PatchCore memory bank on {fit_count} images...")
            fit_tensor = preprocessor.preprocess_batch(image_paths[:fit_count])
            model.fit(fit_tensor)

            # Save memory bank
            models_dir = os.path.join(settings.UPLOAD_DIR, "models")
            os.makedirs(models_dir, exist_ok=True)
            model.save(os.path.join(models_dir, f"{run_id}_patchcore.npy"))

            n_processed = 0
            n_anomalies = 0

            for batch_paths, batch_tensor in preprocessor.preprocess_iter(image_paths, batch_size):
                scores, anomaly_maps = model.predict(batch_tensor)

                for i, (path, score, amap) in enumerate(zip(batch_paths, scores, anomaly_maps)):
                    global_idx = n_processed + i
                    is_anomaly = float(score) > threshold
                    if is_anomaly:
                        n_anomalies += 1

                    loc_path = None
                    if is_anomaly:
                        try:
                            loc_path = _save_anomaly_map(path, amap, run_id, global_idx)
                        except Exception as e:
                            logger.warning(f"Could not save anomaly map: {e}")

                    db.add(Anomaly(
                        source_type="image",
                        source_record_id=source_ids[global_idx],
                        analysis_id=run_id,
                        machine_id=machine_ids[global_idx],
                        prediction="anomaly" if is_anomaly else "normal",
                        anomaly_score=round(float(score), 6),
                        model_name=model_name,
                        localization_path=loc_path,
                        verification_status="inferred",
                        source_file=os.path.basename(path),
                    ))

                n_processed += len(batch_paths)
                model_run.progress = n_processed / len(image_paths)
                model_run.n_records_processed = n_processed
                db.commit()
                logger.info(f"Image analysis progress: {n_processed}/{len(image_paths)}")

        else:
            raise ValueError(f"Unknown image model: {model_name}. Supported: patchcore, resnet18, resnet50, efficientnet_b0")

        model_run.status = "completed"
        model_run.progress = 1.0
        model_run.n_records_processed = len(image_paths)
        db.commit()

        logger.info(f"Image analysis complete: {n_processed} processed, {n_anomalies} anomalies")
        return {
            "analysis_id": run_id,
            "model_name": model_name,
            "n_processed": n_processed,
            "n_anomalies": n_anomalies,
            "n_normal": n_processed - n_anomalies,
            "status": "completed",
        }

    except Exception as exc:
        logger.error(f"Image analysis failed: {exc}", exc_info=True)
        model_run.status = "failed"
        model_run.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"analysis_id": run_id, "status": "failed", "error": str(exc)}


def _save_anomaly_map(image_path: str, anomaly_map: np.ndarray, analysis_id: str, idx: int) -> str:
    """Overlay anomaly heatmap on original image and save to disk. Returns file path."""
    import cv2

    output_dir = os.path.join(settings.UPLOAD_DIR, "results", analysis_id)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"loc_{idx:05d}.png")

    original = cv2.imread(image_path)
    if original is None:
        # Save raw heatmap only
        heatmap_u8 = np.uint8(255 * np.clip(anomaly_map, 0, 1))
        colored = cv2.applyColorMap(cv2.resize(heatmap_u8, (224, 224)), cv2.COLORMAP_JET)
        cv2.imwrite(output_path, colored)
    else:
        h, w = original.shape[:2]
        heatmap_u8 = np.uint8(255 * np.clip(anomaly_map, 0, 1))
        heatmap_resized = cv2.resize(heatmap_u8, (w, h))
        colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        overlaid = cv2.addWeighted(original, 0.6, colored, 0.4, 0)
        cv2.imwrite(output_path, overlaid)

    return output_path


def generate_gradcam(
    db: Session,
    model_path: str,
    image_path: str,
    target_class: Optional[int] = None,
) -> str:
    """Generate Grad-CAM heatmap overlay for a CNN model. Returns path to saved PNG."""
    import cv2

    from app.ml.image.cnn_classifier import CNNClassifier
    from app.ml.image.grad_cam import GradCAM
    from app.ml.image.preprocessing import ImagePreprocessor

    model = CNNClassifier(backbone="resnet18", device=settings.ML_DEVICE)
    model.load(model_path)

    preprocessor = ImagePreprocessor()
    input_tensor = preprocessor.preprocess(image_path).unsqueeze(0).to(model.device)

    grad_cam = GradCAM(model.model, model.target_layer)
    heatmap = grad_cam.generate(input_tensor, target_class)

    original = cv2.imread(image_path)
    if original is None:
        raise ValueError(f"Cannot read image: {image_path}")

    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    overlaid = grad_cam.overlay(original_rgb, heatmap)

    output_dir = os.path.join(settings.UPLOAD_DIR, "gradcam")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"gradcam_{_uuid.uuid4().hex[:8]}.png")
    cv2.imwrite(output_path, cv2.cvtColor(overlaid, cv2.COLOR_RGB2BGR))
    return output_path


# ---------------------------------------------------------------------------
# Phase 4: Training, model management, experiments, prediction details
# ---------------------------------------------------------------------------

AVAILABLE_MODELS = {
    "patchcore": {
        "label": "PatchCore (Unsupervised, ResNet18 backbone)",
        "type": "unsupervised",
        "requires_labels": False,
        "supports_localization": True,
        "supports_gradcam": False,
        "min_images": 3,
        "description": "Feature-based anomaly detection using a memory bank of normal patch features. "
                       "Produces anomaly scores and spatial anomaly maps. Does not require labels.",
    },
    "resnet18": {
        "label": "ResNet18 Classifier (Supervised)",
        "type": "supervised",
        "requires_labels": True,
        "supports_localization": False,
        "supports_gradcam": True,
        "min_images": 10,
        "description": "Transfer learning with pretrained ResNet18. Fine-tunes the classification head. "
                       "Requires labeled images (defect_label or anomaly_label column). Supports Grad-CAM.",
    },
    "resnet50": {
        "label": "ResNet50 Classifier (Supervised)",
        "type": "supervised",
        "requires_labels": True,
        "supports_localization": False,
        "supports_gradcam": True,
        "min_images": 20,
        "description": "Deeper ResNet50 backbone for supervised classification. Requires more data than ResNet18.",
    },
    "efficientnet_b0": {
        "label": "EfficientNet-B0 Classifier (Supervised)",
        "type": "supervised",
        "requires_labels": True,
        "supports_localization": False,
        "supports_gradcam": True,
        "min_images": 15,
        "description": "EfficientNet-B0 backbone for supervised classification. Good accuracy/efficiency tradeoff.",
    },
    "autoencoder": {
        "label": "Autoencoder (Unsupervised)",
        "type": "unsupervised",
        "requires_labels": False,
        "supports_localization": False,
        "supports_gradcam": False,
        "min_images": 10,
        "description": "Convolutional autoencoder trained to reconstruct normal images. "
                       "Anomaly score = reconstruction error. Does not require labels.",
    },
}


def get_available_models() -> list[dict]:
    """Return list of available model architectures with their capabilities."""
    return [
        {"name": name, **info}
        for name, info in AVAILABLE_MODELS.items()
    ]


def get_image_compatible_datasets(db: Session) -> list[dict]:
    """List datasets that contain image files or have an image_path column mapped."""
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    result = []
    for d in datasets:
        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == str(d.id)).all()
        has_images = any(
            f.filename.rsplit(".", 1)[-1].lower() in ("jpg", "jpeg", "png", "tiff", "bmp")
            for f in files if f.filename
        )
        has_image_path = db.query(DatasetMapping).filter(
            DatasetMapping.dataset_id == str(d.id),
            DatasetMapping.role == "image_path"
        ).first() is not None
        if has_images or has_image_path:
            mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == str(d.id)).all()
            has_labels = any(m.role in ("defect_label", "anomaly_label", "image_label") for m in mappings)
            label_col = next((m.column_name for m in mappings if m.role in ("defect_label", "anomaly_label", "image_label")), None)

            label_distribution = None
            if has_labels and label_col:
                # Try to read label distribution from the data
                for f in files:
                    if f.filepath.endswith((".csv", ".xlsx", ".json")) and label_col:
                        try:
                            import pandas as pd
                            df = pd.read_csv(f.filepath) if f.filepath.endswith(".csv") else pd.read_excel(f.filepath)
                            if label_col in df.columns:
                                label_distribution = {str(k): int(v) for k, v in df[label_col].value_counts().items()}
                                break
                        except Exception:
                            pass

            result.append({
                "id": str(d.id),
                "name": d.name,
                "type": d.type,
                "status": d.status,
                "n_files": d.n_files,
                "n_records": d.n_records,
                "has_labels": has_labels,
                "label_distribution": label_distribution,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            })
    return result


def train_image_model(
    db: Session,
    dataset_id: str,
    model_name: str = "resnet18",
    params: Optional[dict] = None,
) -> dict:
    """Train a supervised image classification model.

    Requires labeled images (defect_label or anomaly_label column mapped).
    Implements group-aware data splitting to prevent leakage.
    Returns experiment metadata with training history.
    """
    import torch
    import numpy as np
    from sklearn.model_selection import train_test_split

    params = params or {}
    epochs = int(params.get("epochs", 10))
    lr = float(params.get("learning_rate", 1e-3))
    batch_size = int(params.get("batch_size", 16))
    target_size = tuple(params.get("target_size", list(settings.ML_IMAGE_SIZE)))
    split_method = params.get("split_method", "random")  # random, by_machine, by_inspection
    test_ratio = float(params.get("test_ratio", 0.2))
    val_ratio = float(params.get("val_ratio", 0.15))

    ds_id = validate_id(dataset_id, "dataset_id")
    model_info = AVAILABLE_MODELS.get(model_name)
    if not model_info:
        return {"status": "failed", "error": f"Unknown model: {model_name}"}

    if model_info["requires_labels"]:
        # Check for labels
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
        label_col = next((m.column_name for m in mappings if m.role in ("defect_label", "anomaly_label", "image_label")), None)
        if not label_col:
            return {
                "status": "failed",
                "error": f"Model '{model_name}' requires labels. Map a defect_label, anomaly_label, or image_label column in Dataset Management first.",
                "required_data": "At least one label column must be mapped.",
            }

    # Create experiment record
    experiment = ModelRun(
        model_name=model_name,
        model_type="image",
        task="training",
        dataset_ids=[ds_id],
        config={
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "target_size": list(target_size), "split_method": split_method,
            "test_ratio": test_ratio, "val_ratio": val_ratio,
        },
        status="running",
        progress=0.0,
    )
    db.add(experiment)
    db.flush()
    exp_id = str(experiment.id)

    try:
        # Collect labeled image data
        dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
        if not dataset:
            raise ValueError(f"Dataset {ds_id} not found")

        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
        image_path_col = next((m.column_name for m in mappings if m.role == "image_path"), None)
        machine_col = next((m.column_name for m in mappings if m.role == "machine_id"), None)
        inspection_col = next((m.column_name for m in mappings if m.role == "inspection_id"), None)
        label_col = next((m.column_name for m in mappings if m.role in ("defect_label", "anomaly_label", "image_label")), None)

        image_data = []  # list of {path, label, machine_id, inspection_id}

        if image_path_col and label_col:
            import pandas as pd
            for f in files:
                if f.filepath.endswith((".csv", ".xlsx", ".json")):
                    try:
                        df = pd.read_csv(f.filepath) if f.filepath.endswith(".csv") else pd.read_excel(f.filepath)
                        if image_path_col in df.columns and label_col in df.columns:
                            upload_dir = os.path.dirname(f.filepath)
                            for _, row in df.iterrows():
                                raw_path = str(row[image_path_col])
                                full = os.path.join(upload_dir, raw_path) if not os.path.isabs(raw_path) else raw_path
                                if os.path.exists(full):
                                    image_data.append({
                                        "path": full,
                                        "label": str(row[label_col]),
                                        "machine_id": str(row[machine_col]) if machine_col and machine_col in df.columns else None,
                                        "inspection_id": str(row[inspection_col]) if inspection_col and inspection_col in df.columns else None,
                                        "source_id": str(row.name),
                                    })
                    except Exception as e:
                        logger.warning(f"Could not read tabular file {f.filename}: {e}")

        # Also check for direct image files with folder-based labels
        if not image_data:
            for f in files:
                ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
                if ext in ("jpg", "jpeg", "png", "tiff", "bmp") and os.path.exists(f.filepath):
                    # Try to infer label from folder name (normal/ vs anomaly/)
                    parent_dir = os.path.basename(os.path.dirname(f.filepath)).lower()
                    label = "anomaly" if "anomal" in parent_dir or "defect" in parent_dir else "normal"
                    image_data.append({
                        "path": f.filepath,
                        "label": label,
                        "machine_id": None,
                        "inspection_id": None,
                        "source_id": f.filename,
                    })

        if not image_data:
            experiment.status = "failed"
            experiment.error_message = "No valid labeled images found. Ensure images exist and labels are mapped."
            db.commit()
            return {"experiment_id": exp_id, "status": "failed",
                    "error": "No valid labeled images found. Ensure images exist and labels are mapped."}

        n_images = len(image_data)
        if n_images < model_info["min_images"]:
            experiment.status = "failed"
            experiment.error_message = f"Insufficient images: {n_images} found, need at least {model_info['min_images']}"
            db.commit()
            return {"experiment_id": exp_id, "status": "failed",
                    "error": f"Insufficient images: {n_images} found, need at least {model_info['min_images']} for {model_name}"}

        # Determine classes
        labels_list = [d["label"] for d in image_data]
        unique_labels = sorted(set(labels_list))
        n_classes = len(unique_labels)
        label_to_idx = {label: i for i, label in enumerate(unique_labels)}

        if n_classes < 2:
            experiment.status = "failed"
            experiment.error_message = f"Need at least 2 classes for classification, found {n_classes}"
            db.commit()
            return {"experiment_id": exp_id, "status": "failed",
                    "error": f"Need at least 2 classes for classification, found {n_classes} class(es): {unique_labels}"}

        logger.info(f"Training {model_name}: {n_images} images, {n_classes} classes: {unique_labels}")

        # --- Group-aware data splitting ---
        indices = list(range(n_images))

        if split_method == "by_machine" and machine_col:
            # Split by machine_id — all images of one machine go to same split
            machine_ids = [d["machine_id"] or f"unknown_{i}" for i, d in enumerate(image_data)]
            unique_machines = list(set(machine_ids))
            np.random.seed(settings.ML_RANDOM_SEED)
            n_test_machines = max(1, int(len(unique_machines) * test_ratio))
            test_machines = set(np.random.choice(unique_machines, size=min(n_test_machines, len(unique_machines)), replace=False))
            train_idx = [i for i in indices if machine_ids[i] not in test_machines]
            test_idx = [i for i in indices if machine_ids[i] in test_machines]
        elif split_method == "by_inspection" and inspection_col:
            inspection_ids = [d["inspection_id"] or f"unknown_{i}" for i, d in enumerate(image_data)]
            unique_inspections = list(set(inspection_ids))
            np.random.seed(settings.ML_RANDOM_SEED)
            n_test = max(1, int(len(unique_inspections) * test_ratio))
            test_inspections = set(np.random.choice(unique_inspections, size=min(n_test, len(unique_inspections)), replace=False))
            train_idx = [i for i in indices if inspection_ids[i] not in test_inspections]
            test_idx = [i for i in indices if inspection_ids[i] in test_inspections]
        else:
            # Random stratified split
            train_idx, test_idx = train_test_split(
                indices, test_size=test_ratio, random_state=settings.ML_RANDOM_SEED,
                stratify=[labels_list[i] for i in indices] if n_classes > 1 else None
            )

        # Further split train into train/val
        if len(train_idx) > 4:
            train_idx, val_idx = train_test_split(
                train_idx, test_size=val_ratio, random_state=settings.ML_RANDOM_SEED,
                stratify=[labels_list[i] for i in train_idx] if n_classes > 1 else None
            )
        else:
            val_idx = []

        logger.info(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
        experiment.config["split_counts"] = {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}
        experiment.config["classes"] = unique_labels
        experiment.n_records_total = n_images
        db.commit()

        # --- Lazy ML imports ---
        from app.ml.image.preprocessing import ImagePreprocessor
        from app.ml.image.cnn_classifier import CNNClassifier
        from torch.utils.data import DataLoader, Dataset

        preprocessor = ImagePreprocessor(target_size=target_size)

        # Build simple dataset
        class ImageDataset(Dataset):
            def __init__(self, data_items, preproc, label_map):
                self.items = data_items
                self.preproc = preproc
                self.label_map = label_map
            def __len__(self):
                return len(self.items)
            def __getitem__(self, idx):
                item = self.items[idx]
                tensor = self.preproc.preprocess(item["path"])
                label = self.label_map[item["label"]]
                return tensor, label

        train_items = [image_data[i] for i in train_idx]
        val_items = [image_data[i] for i in val_idx]
        test_items = [image_data[i] for i in test_idx]

        train_ds = ImageDataset(train_items, preprocessor, label_to_idx)
        val_ds = ImageDataset(val_items, preprocessor, label_to_idx) if val_items else None
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size) if val_ds else None

        # --- Train model ---
        classifier = CNNClassifier(
            backbone=model_name if model_name != "patchcore" else "resnet18",
            n_classes=n_classes,
            device=settings.ML_DEVICE,
        )

        train_result = classifier.train(train_loader, val_loader, epochs=epochs, lr=lr)
        history = train_result.get("history", [])

        # Save model checkpoint
        models_dir = os.path.join(settings.UPLOAD_DIR, "models")
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, f"{exp_id}_{model_name}.pth")
        classifier.save(model_path)

        # Evaluate on test set if available
        test_metrics = {}
        if test_items:
            test_ds = ImageDataset(test_items, preprocessor, label_to_idx)
            test_loader = DataLoader(test_ds, batch_size=batch_size)
            y_true, y_pred = [], []
            classifier.model.eval()
            with torch.no_grad():
                for images, labels in test_loader:
                    images = images.to(classifier.device)
                    labels = labels.to(classifier.device)
                    outputs = classifier.model(images)
                    _, predicted = outputs.max(1)
                    y_true.extend(labels.cpu().numpy().tolist())
                    y_pred.extend(predicted.cpu().numpy().tolist())

            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
            test_metrics = {
                "test_accuracy": float(accuracy_score(y_true, y_pred, )) if len(y_true) > 0 else 0,
                "test_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
                "test_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
                "test_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
                "test_confusion_matrix": confusion_matrix(y_true, y_pred).tolist() if len(set(y_true)) > 1 else [],
                "test_n_samples": len(y_true),
            }

        experiment.status = "completed"
        experiment.progress = 1.0
        experiment.n_records_processed = n_images
        experiment.model_path = model_path
        experiment.metrics = {
            "n_classes": n_classes,
            "classes": unique_labels,
            "split_counts": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
            "train_history": history,
            **test_metrics,
        }
        db.commit()

        logger.info(f"Training complete: {model_name}, {n_images} images, {n_classes} classes")
        return {
            "experiment_id": exp_id,
            "model_name": model_name,
            "status": "completed",
            "n_images": n_images,
            "n_classes": n_classes,
            "classes": unique_labels,
            "split_counts": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
            "model_path": model_path,
            "train_history_length": len(history),
            "test_metrics": test_metrics if test_metrics else None,
            "message": f"Training completed. {len(test_metrics)} test metrics computed." if test_metrics else "Training completed. No test set for evaluation.",
        }

    except Exception as exc:
        logger.error(f"Image training failed: {exc}", exc_info=True)
        experiment.status = "failed"
        experiment.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"experiment_id": exp_id, "status": "failed", "error": str(exc)}


def get_image_experiments(db: Session) -> list[dict]:
    """List all image model runs (training + inference)."""
    runs = db.query(ModelRun).filter(ModelRun.model_type == "image").order_by(ModelRun.created_at.desc()).all()
    return [
        {
            "id": str(r.id),
            "model_name": r.model_name,
            "task": r.task,
            "status": r.status,
            "progress": r.progress,
            "n_records_processed": r.n_records_processed,
            "n_records_total": r.n_records_total,
            "metrics": r.metrics,
            "model_path": r.model_path,
            "error_message": r.error_message,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }
        for r in runs
    ]


def get_experiment_detail(db: Session, experiment_id: str) -> dict:
    """Get a single experiment with full details including training history."""
    exp_id = validate_id(experiment_id, "experiment_id")
    exp = db.query(ModelRun).filter(ModelRun.id == exp_id).first()
    if not exp:
        return {"error": "Experiment not found"}

    return {
        "id": str(exp.id),
        "model_name": exp.model_name,
        "task": exp.task,
        "status": exp.status,
        "progress": exp.progress,
        "config": exp.config,
        "metrics": exp.metrics,
        "model_path": exp.model_path,
        "n_records_processed": exp.n_records_processed,
        "n_records_total": exp.n_records_total,
        "error_message": exp.error_message,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "started_at": exp.started_at.isoformat() if exp.started_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    }


def get_prediction_detail(db: Session, prediction_id: str) -> dict:
    """Get full detail for a single image prediction."""
    pred_id = validate_id(prediction_id, "prediction_id")
    anomaly = db.query(Anomaly).filter(Anomaly.id == pred_id).first()
    if not anomaly:
        return {"error": "Prediction not found"}

    # Get associated image record if available
    image_record = db.query(ImageRecord).filter(
        ImageRecord.source_record_id == anomaly.source_record_id
    ).first()

    return {
        "id": str(anomaly.id),
        "source_type": anomaly.source_type,
        "source_record_id": anomaly.source_record_id,
        "analysis_id": str(anomaly.analysis_id) if anomaly.analysis_id else None,
        "machine_id": anomaly.machine_id,
        "component_id": anomaly.component_id,
        "prediction": anomaly.prediction,
        "anomaly_score": anomaly.anomaly_score,
        "confidence": anomaly.confidence,
        "model_name": anomaly.model_name,
        "localization_url": f"/uploads/results/{str(anomaly.analysis_id)}/{os.path.basename(anomaly.localization_path)}" if anomaly.localization_path else None,
        "gradcam_url": f"/uploads/gradcam/{os.path.basename(anomaly.gradcam_path)}" if anomaly.gradcam_path else None,
        "verification_status": anomaly.verification_status,
        "source_file": anomaly.source_file,
        "timestamp": anomaly.timestamp.isoformat() if anomaly.timestamp else None,
        "created_at": anomaly.created_at.isoformat() if anomaly.created_at else None,
        "image_record": {
            "filename": image_record.filename if image_record else None,
            "filepath": image_record.filepath if image_record else None,
            "width": image_record.width if image_record else None,
            "height": image_record.height if image_record else None,
            "label": image_record.label if image_record else None,
            "inspection_id": image_record.inspection_id if image_record else None,
        } if image_record else None,
    }


def explain_prediction(db: Session, prediction_id: str) -> dict:
    """Generate explanation for a specific prediction.

    For PatchCore: returns the anomaly map (already saved during inference).
    For CNN classifiers: generates Grad-CAM heatmap.
    Returns compatibility info if the method doesn't support this prediction's model.
    """
    pred_id = validate_id(prediction_id, "prediction_id")
    anomaly = db.query(Anomaly).filter(Anomaly.id == pred_id).first()
    if not anomaly:
        return {"error": "Prediction not found"}

    model_name = anomaly.model_name or ""
    model_info = AVAILABLE_MODELS.get(model_name, {})

    # If anomaly map already exists (PatchCore), return it
    if anomaly.localization_path and os.path.exists(anomaly.localization_path):
        return {
            "method": "anomaly_map",
            "model_name": model_name,
            "compatible": True,
            "explanation_url": f"/uploads/results/{str(anomaly.analysis_id)}/{os.path.basename(anomaly.localization_path)}",
            "description": "PatchCore spatial anomaly map showing per-patch anomaly distances.",
            "source_prediction_id": str(anomaly.id),
        }

    # If Grad-CAM is supported, try to generate it
    if model_info.get("supports_gradcam", False):
        # Find the model checkpoint
        exp = db.query(ModelRun).filter(ModelRun.id == anomaly.analysis_id).first()
        if exp and exp.model_path and os.path.exists(exp.model_path):
            try:
                # Find the original image
                image_record = db.query(ImageRecord).filter(
                    ImageRecord.source_record_id == anomaly.source_record_id
                ).first()

                image_path = image_record.filepath if image_record else None
                if not image_path:
                    # Try to find the image file directly
                    files = db.query(DatasetFile).filter(
                        DatasetFile.dataset_id == (exp.dataset_ids[0] if exp.dataset_ids else None)
                    ).all()
                    for f in files:
                        if f.filename == anomaly.source_record_id or anomaly.source_file in f.filename:
                            image_path = f.filepath
                            break

                if image_path and os.path.exists(image_path):
                    gradcam_path = generate_gradcam(db, exp.model_path, image_path)
                    # Update anomaly record with gradcam path
                    anomaly.gradcam_path = gradcam_path
                    db.commit()
                    return {
                        "method": "grad_cam",
                        "model_name": model_name,
                        "compatible": True,
                        "explanation_url": f"/uploads/gradcam/{os.path.basename(gradcam_path)}",
                        "description": "Grad-CAM heatmap showing regions that influenced the model's prediction.",
                        "source_prediction_id": str(anomaly.id),
                    }
            except Exception as e:
                logger.warning(f"Grad-CAM generation failed: {e}")

    # Not compatible
    return {
        "method": None,
        "model_name": model_name,
        "compatible": False,
        "description": f"Explainability is not available for model '{model_name}'. "
                       f"This model does not support spatial localization or Grad-CAM. "
                       f"Model type: {model_info.get('type', 'unknown')}.",
        "source_prediction_id": str(anomaly.id),
    }
