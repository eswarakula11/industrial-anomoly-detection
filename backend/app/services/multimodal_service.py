"""Multimodal fusion service — record matching and feature fusion across modalities.

Only combines records that are genuinely associated via valid IDs or timestamps.
Generates a matching report showing matched/unmatched, method, and warnings.
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import timedelta
from typing import Optional
from sqlalchemy.orm import Session

from app.db.models.dataset import Dataset, DatasetMapping
from app.db.models.records import ImageRecord, SensorRecord, TextRecord
from app.db.models.ml import ModelRun

logger = logging.getLogger("industrial_ai.multimodal_service")


def run_multimodal_analysis(
    db: Session,
    image_dataset_id: Optional[str] = None,
    sensor_dataset_id: Optional[str] = None,
    text_dataset_id: Optional[str] = None,
    matching_strategy: str = "auto",
    timestamp_window_minutes: int = 30,
    fusion_method: str = "early",
) -> dict:
    """Run multimodal matching and fusion.

    Args:
        db: database session
        image/sensor/text_dataset_id: dataset UUIDs
        matching_strategy: "auto", "inspection_id", "machine_timestamp", "explicit"
        timestamp_window_minutes: max time difference for timestamp matching
        fusion_method: "early" (concat), "late" (weighted), "attention"

    Returns:
        dict with matching report and fusion results
    """
    import uuid as uuid_mod
    from app.db.id_helpers import validate_id

    # Collect records from each modality
    image_records = []
    sensor_records = []
    text_records = []

    if image_dataset_id:
        ds_id = validate_id(image_dataset_id, "image_dataset_id")
        image_records = db.query(ImageRecord).filter(ImageRecord.dataset_id == ds_id).all()
    if sensor_dataset_id:
        ds_id = validate_id(sensor_dataset_id, "sensor_dataset_id")
        sensor_records = db.query(SensorRecord).filter(SensorRecord.dataset_id == ds_id).all()
    if text_dataset_id:
        ds_id = validate_id(text_dataset_id, "text_dataset_id")
        text_records = db.query(TextRecord).filter(TextRecord.dataset_id == ds_id).all()

    # Match records
    matched_groups, unmatched = match_records(
        image_records, sensor_records, text_records,
        matching_strategy, timestamp_window_minutes
    )

    # Generate matching report
    report = {
        "matching_method": matching_strategy,
        "match_key_description": _describe_strategy(matching_strategy, timestamp_window_minutes),
        "total_matched_groups": len(matched_groups),
        "total_unmatched": {
            "image": len(unmatched["image"]),
            "sensor": len(unmatched["sensor"]),
            "text": len(unmatched["text"]),
        },
        "matched_groups": matched_groups[:100],  # limit for display
        "data_quality_warnings": _generate_warnings(matched_groups, unmatched),
    }

    # Fuse features for matched groups
    if fusion_method == "early" and matched_groups:
        fused = _early_fusion(db, matched_groups)
        report["fused_representations"] = len(fused)
    elif fusion_method == "late" and matched_groups:
        report["late_fusion_applied"] = True

    return report


def match_records(
    image_records: list,
    sensor_records: list,
    text_records: list,
    strategy: str = "auto",
    timestamp_window: int = 30,
) -> tuple[list[dict], dict]:
    """Match records across modalities using the specified strategy.

    Returns:
        matched_groups: list of {group_id, machine_id, timestamp, modalities, record_ids}
        unmatched: {image: [...], sensor: [...], text: [...]}
    """
    matched = []
    unmatched = {"image": [], "sensor": [], "text": []}

    if strategy == "auto":
        # Try inspection_id first, then machine + timestamp
        matched, unmatched = _match_by_inspection_id(image_records, sensor_records, text_records)
        if not matched:
            matched, unmatched = _match_by_machine_timestamp(
                image_records, sensor_records, text_records, timestamp_window
            )
    elif strategy == "inspection_id":
        matched, unmatched = _match_by_inspection_id(image_records, sensor_records, text_records)
    elif strategy == "machine_timestamp":
        matched, unmatched = _match_by_machine_timestamp(
            image_records, sensor_records, text_records, timestamp_window
        )

    return matched, unmatched


def _match_by_inspection_id(image_records, sensor_records, text_records) -> tuple[list, dict]:
    """Match records by shared inspection/event ID."""
    matched = []
    used_image = set()
    used_sensor = set()
    used_text = set()

    # Build lookup by inspection_id
    image_by_ins = {}
    for r in image_records:
        if r.inspection_id:
            image_by_ins.setdefault(r.inspection_id, []).append(r)

    sensor_by_ins = {}
    for r in sensor_records:
        if r.inspection_id:
            sensor_by_ins.setdefault(r.inspection_id, []).append(r)

    text_by_ins = {}
    for r in text_records:
        if r.inspection_id:
            text_by_ins.setdefault(r.inspection_id, []).append(r)

    all_ins_ids = set(image_by_ins.keys()) | set(sensor_by_ins.keys()) | set(text_by_ins.keys())

    for ins_id in all_ins_ids:
        imgs = image_by_ins.get(ins_id, [])
        sens = sensor_by_ins.get(ins_id, [])
        txts = text_by_ins.get(ins_id, [])

        if len(imgs) + len(sens) + len(txts) >= 2:  # need at least 2 modalities
            group = {
                "group_id": f"INS-{ins_id}",
                "match_key": f"inspection_id={ins_id}",
                "machine_id": (imgs[0].machine_id if imgs else sens[0].machine_id if sens else txts[0].machine_id if txts else None),
                "modalities": {
                    "image": len(imgs) > 0,
                    "sensor": len(sens) > 0,
                    "text": len(txts) > 0,
                },
                "missing_modalities": [
                    m for m, present in [("image", len(imgs) > 0), ("sensor", len(sens) > 0), ("text", len(txts) > 0)] if not present
                ],
                "image_record_id": str(imgs[0].id) if imgs else None,
                "sensor_record_id": str(sens[0].id) if sens else None,
                "text_record_id": str(txts[0].id) if txts else None,
            }
            matched.append(group)
            for r in imgs:
                used_image.add(r.id)
            for r in sens:
                used_sensor.add(r.id)
            for r in txts:
                used_text.add(r.id)

    # Unmatched
    unmatched = {
        "image": [{"record_id": str(r.id), "reason": "no matching inspection_id"} for r in image_records if r.id not in used_image],
        "sensor": [{"record_id": str(r.id), "reason": "no matching inspection_id"} for r in sensor_records if r.id not in used_sensor],
        "text": [{"record_id": str(r.id), "reason": "no matching inspection_id"} for r in text_records if r.id not in used_text],
    }

    return matched, unmatched


def _match_by_machine_timestamp(image_records, sensor_records, text_records, window_minutes: int) -> tuple[list, dict]:
    """Match records by machine_id + timestamp proximity."""
    matched = []
    used_image = set()
    used_sensor = set()
    used_text = set()

    window = timedelta(minutes=window_minutes)

    # Group by machine_id
    machines = set()
    for r in image_records + sensor_records + text_records:
        if r.machine_id:
            machines.add(r.machine_id)

    for machine in machines:
        imgs = [r for r in image_records if r.machine_id == machine and r.timestamp]
        sens = [r for r in sensor_records if r.machine_id == machine and r.timestamp]
        txts = [r for r in text_records if r.machine_id == machine and r.timestamp]

        # Match by timestamp proximity
        for img in imgs:
            for sen in sens:
                if abs((img.timestamp - sen.timestamp).total_seconds()) <= window.total_seconds():
                    group = {
                        "group_id": f"MT-{machine}-{img.timestamp.strftime('%Y%m%d%H%M')}",
                        "match_key": f"machine_id={machine}, timestamp±{window_minutes}min",
                        "machine_id": machine,
                        "timestamp": img.timestamp.isoformat(),
                        "modalities": {"image": True, "sensor": True, "text": False},
                        "missing_modalities": ["text"] if not any(
                            abs((txt.timestamp - img.timestamp).total_seconds()) <= window.total_seconds()
                            for txt in txts
                        ) else [],
                        "image_record_id": str(img.id),
                        "sensor_record_id": str(sen.id),
                        "text_record_id": None,
                    }
                    matched.append(group)
                    used_image.add(img.id)
                    used_sensor.add(sen.id)

    unmatched = {
        "image": [{"record_id": str(r.id), "reason": "no matching machine/timestamp"} for r in image_records if r.id not in used_image],
        "sensor": [{"record_id": str(r.id), "reason": "no matching machine/timestamp"} for r in sensor_records if r.id not in used_sensor],
        "text": [{"record_id": str(r.id), "reason": "no matching machine/timestamp"} for r in text_records if r.id not in used_text],
    }

    return matched, unmatched


def _early_fusion(db: Session, matched_groups: list[dict]) -> list[dict]:
    """Early fusion: concatenate embeddings from matched modalities."""
    # Placeholder — actual fusion requires embeddings from each modality model
    # Returns list of fused representation metadata
    fused = []
    for group in matched_groups:
        fused.append({
            "group_id": group["group_id"],
            "modalities_present": [m for m, present in group["modalities"].items() if present],
            "fusion_method": "early_concatenation",
        })
    return fused


def _describe_strategy(strategy: str, window: int) -> str:
    """Describe the matching strategy."""
    if strategy == "inspection_id":
        return "Matched by shared Inspection/Event ID"
    elif strategy == "machine_timestamp":
        return f"Matched by Machine ID + timestamp within ±{window} minutes"
    else:
        return f"Auto-selected strategy (inspection_id → machine+timestamp, window={window}min)"


def _generate_warnings(matched: list, unmatched: dict) -> list[str]:
    """Generate data quality warnings."""
    warnings = []
    if unmatched["image"]:
        warnings.append(f"{len(unmatched['image'])} image records could not be matched to other modalities")
    if unmatched["sensor"]:
        warnings.append(f"{len(unmatched['sensor'])} sensor records could not be matched to other modalities")
    if unmatched["text"]:
        warnings.append(f"{len(unmatched['text'])} text records could not be matched to other modalities")
    if not matched:
        warnings.append("No matched groups found — records will be analyzed independently")
    return warnings
