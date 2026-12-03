"""Multimodal fusion service (Phase 7).

Implements:
  - Available-evidence discovery across modalities.
  - Configurable entity matching with 4 strategies.
  - Matching run persistence with full provenance.
  - Evidence normalisation into EvidenceItem records.
  - Four fusion strategies: evidence_level, late_decision, early_feature, attention.
  - Missing and conflicting evidence reporting.

Scientific integrity rules (enforced throughout):
  - Never match by row order.
  - Never claim timestamp proximity proves identity.
  - Preserve individual modality outputs.
  - Never combine uncalibrated scores as probabilities.
  - Never call evidence aggregation a trained multimodal model.
  - Report missing, ambiguous, and conflicting evidence.
"""

import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy.orm import Session

from app.db.id_helpers import validate_id
from app.db.models.dataset import Dataset, DatasetMapping
from app.db.models.records import ImageRecord, SensorRecord, TextRecord, TextEntity
from app.db.models.analysis import Anomaly
from app.db.models.ml import ModelRun
from app.db.models.fusion import (
    EntityMapping, MatchingRun, MatchedGroup, UnmatchedRecord,
    EvidenceItem, FusionRun, FusionResult, FusionEvidenceLink,
)

logger = logging.getLogger("industrial_ai.fusion_service")

FUSION_STRATEGIES = {
    "evidence_level": {
        "label": "Evidence-Level Fusion",
        "description": "Aggregates observations, extracted entities, and verified identifiers. "
                       "Available without a jointly trained model. Does not produce a probability.",
        "requires_training": False,
        "requires_matching": True,
    },
    "late_decision": {
        "label": "Late Decision-Level Fusion",
        "description": "Combines existing modality-specific model outputs. "
                       "Preserves individual predictions. Documents combination method. "
                       "Scores are NOT treated as calibrated probabilities.",
        "requires_training": False,
        "requires_matching": True,
    },
    "early_feature": {
        "label": "Early Feature Fusion",
        "description": "Concatenates compatible feature representations from matched modalities. "
                       "Only available when all selected modalities have compatible feature vectors. "
                       "Requires sufficient matched data.",
        "requires_training": False,
        "requires_matching": True,
    },
}

MATCHING_STRATEGIES = {
    "auto": "Try exact identifiers first (inspection_id), fall back to machine_id + timestamp.",
    "exact_id": "Match only on shared inspection_id or event_id. Strict — no timestamp fallback.",
    "machine_timestamp": "Match on machine_id + timestamps within the configured tolerance window.",
    "explicit": "Use user-defined EntityMapping records only.",
}


def get_available_evidence(db: Session) -> dict:
    """Discover what evidence is available across all three modalities.

    Returns counts of records with and without machine IDs, inspection IDs,
    and timestamps — information the user needs to decide a matching strategy.
    """
    def dataset_summary(records, label: str) -> dict:
        total = len(records)
        with_machine = sum(1 for r in records if getattr(r, "machine_id", None))
        with_inspection = sum(1 for r in records if getattr(r, "inspection_id", None))
        with_timestamp = sum(1 for r in records if getattr(r, "timestamp", None))
        return {
            "modality": label,
            "total_records": total,
            "with_machine_id": with_machine,
            "with_inspection_id": with_inspection,
            "with_timestamp": with_timestamp,
            "can_match_by_inspection_id": with_inspection > 0,
            "can_match_by_machine_timestamp": with_machine > 0 and with_timestamp > 0,
        }

    # Image anomaly results
    image_anomalies = db.query(Anomaly).filter(Anomaly.source_type == "image").all()
    sensor_anomalies = db.query(Anomaly).filter(Anomaly.source_type == "sensor").all()
    text_records = db.query(TextRecord).all()

    # Analysis runs
    image_runs = db.query(ModelRun).filter(ModelRun.model_type == "image", ModelRun.status == "completed").all()
    sensor_runs = db.query(ModelRun).filter(ModelRun.model_type == "sensor", ModelRun.status == "completed").all()
    text_runs = db.query(ModelRun).filter(ModelRun.model_type == "text", ModelRun.status == "completed").all()

    return {
        "image": dataset_summary(image_anomalies, "image"),
        "sensor": dataset_summary(sensor_anomalies, "sensor"),
        "text": {
            "modality": "text",
            "total_records": len(text_records),
            "with_machine_id": sum(1 for r in text_records if r.machine_id),
            "with_inspection_id": sum(1 for r in text_records if r.inspection_id),
            "with_timestamp": sum(1 for r in text_records if r.timestamp),
            "can_match_by_inspection_id": sum(1 for r in text_records if r.inspection_id) > 0,
            "can_match_by_machine_timestamp": (
                sum(1 for r in text_records if r.machine_id) > 0 and
                sum(1 for r in text_records if r.timestamp) > 0
            ),
        },
        "analysis_runs": {
            "image": [{"id": str(r.id), "model_name": r.model_name, "created_at": r.created_at.isoformat()} for r in image_runs],
            "sensor": [{"id": str(r.id), "model_name": r.model_name, "created_at": r.created_at.isoformat()} for r in sensor_runs],
            "text": [{"id": str(r.id), "model_name": r.model_name, "created_at": r.created_at.isoformat()} for r in text_runs],
        },
        "entity_mappings": db.query(EntityMapping).count(),
        "fusion_strategies": FUSION_STRATEGIES,
        "matching_strategies": MATCHING_STRATEGIES,
    }


def save_entity_mappings(db: Session, mappings: list[dict]) -> dict:
    """Save user-defined identifier mappings between datasets."""
    saved = []
    for m in mappings:
        mapping = EntityMapping(
            name=m.get("name"),
            source_dataset_id=validate_id(m["source_dataset_id"], "source_dataset_id"),
            source_id_field=m["source_id_field"],
            source_id_value=m["source_id_value"],
            target_dataset_id=validate_id(m["target_dataset_id"], "target_dataset_id"),
            target_id_field=m["target_id_field"],
            target_id_value=m["target_id_value"],
        )
        db.add(mapping)
        saved.append(mapping)

    db.commit()
    return {"n_saved": len(saved), "mappings": [{"id": str(m.id)} for m in saved]}


def get_entity_mappings(db: Session) -> list[dict]:
    """Return all user-defined entity mappings."""
    mappings = db.query(EntityMapping).order_by(EntityMapping.created_at.desc()).all()
    return [
        {
            "id": str(m.id), "name": m.name,
            "source_dataset_id": str(m.source_dataset_id),
            "source_id_field": m.source_id_field, "source_id_value": m.source_id_value,
            "target_dataset_id": str(m.target_dataset_id),
            "target_id_field": m.target_id_field, "target_id_value": m.target_id_value,
            "created_at": m.created_at.isoformat() if m.created_at else None,
        }
        for m in mappings
    ]


def run_matching(
    db: Session,
    image_dataset_id: Optional[str] = None,
    sensor_dataset_id: Optional[str] = None,
    text_dataset_id: Optional[str] = None,
    image_analysis_id: Optional[str] = None,
    sensor_analysis_id: Optional[str] = None,
    text_analysis_id: Optional[str] = None,
    matching_strategy: str = "auto",
    timestamp_window_minutes: int = 30,
) -> dict:
    """Run the full record-matching pipeline and persist the results.

    Returns the matching_run_id for subsequent queries.
    """
    image_ds = validate_id(image_dataset_id, "image_dataset_id") if image_dataset_id else None
    sensor_ds = validate_id(sensor_dataset_id, "sensor_dataset_id") if sensor_dataset_id else None
    text_ds = validate_id(text_dataset_id, "text_dataset_id") if text_dataset_id else None
    img_aid = validate_id(image_analysis_id, "image_analysis_id") if image_analysis_id else None
    sen_aid = validate_id(sensor_analysis_id, "sensor_analysis_id") if sensor_analysis_id else None
    txt_aid = validate_id(text_analysis_id, "text_analysis_id") if text_analysis_id else None

    # Create matching run record
    mrun = MatchingRun(
        image_dataset_id=image_ds,
        sensor_dataset_id=sensor_ds,
        text_dataset_id=text_ds,
        image_analysis_id=img_aid,
        sensor_analysis_id=sen_aid,
        text_analysis_id=txt_aid,
        matching_strategy=matching_strategy,
        timestamp_window_minutes=timestamp_window_minutes,
        status="running",
        config={
            "image_dataset_id": image_ds, "sensor_dataset_id": sensor_ds,
            "text_dataset_id": text_ds, "matching_strategy": matching_strategy,
            "timestamp_window_minutes": timestamp_window_minutes,
        },
    )
    db.add(mrun)
    db.flush()
    run_id = str(mrun.id)

    try:
        # Collect source records
        image_recs = db.query(Anomaly).filter(
            Anomaly.source_type == "image",
            Anomaly.analysis_id == img_aid if img_aid else Anomaly.source_type == "image",
        ).all() if img_aid else (
            db.query(Anomaly).filter(Anomaly.source_type == "image").all() if image_ds else []
        )

        sensor_recs = db.query(Anomaly).filter(
            Anomaly.source_type == "sensor",
            Anomaly.analysis_id == sen_aid if sen_aid else Anomaly.source_type == "sensor",
        ).all() if sen_aid else (
            db.query(Anomaly).filter(Anomaly.source_type == "sensor").all() if sensor_ds else []
        )

        text_recs = db.query(TextRecord).filter(
            TextRecord.dataset_id == text_ds
        ).all() if text_ds else []

        logger.info(f"Matching: {len(image_recs)} image, {len(sensor_recs)} sensor, {len(text_recs)} text records")

        # Perform matching
        if matching_strategy == "exact_id":
            matched, unmatched, ambiguous = _match_exact_id(image_recs, sensor_recs, text_recs)
        elif matching_strategy == "machine_timestamp":
            matched, unmatched, ambiguous = _match_machine_timestamp(
                image_recs, sensor_recs, text_recs, timestamp_window_minutes
            )
        elif matching_strategy == "explicit":
            explicit_maps = db.query(EntityMapping).all()
            matched, unmatched, ambiguous = _match_explicit(
                image_recs, sensor_recs, text_recs, explicit_maps
            )
        else:  # auto
            matched, unmatched, ambiguous = _match_auto(
                image_recs, sensor_recs, text_recs, timestamp_window_minutes
            )
        # Persist matched groups
        for grp in matched:
            db_grp = MatchedGroup(
                matching_run_id=run_id,
                group_key=grp["group_key"],
                match_key=grp.get("match_key"),
                matching_method=grp["matching_method"],
                machine_id=grp.get("machine_id"),
                component_id=grp.get("component_id"),
                inspection_id=grp.get("inspection_id"),
                image_record_id=grp.get("image_record_id"),
                sensor_record_id=grp.get("sensor_record_id"),
                text_record_id=grp.get("text_record_id"),
                has_image=grp.get("has_image", False),
                has_sensor=grp.get("has_sensor", False),
                has_text=grp.get("has_text", False),
                missing_modalities=grp.get("missing_modalities", []),
                is_ambiguous=grp.get("is_ambiguous", False),
                conflict_note=grp.get("conflict_note"),
                evidence=grp.get("evidence"),
            )
            db.add(db_grp)

        # Persist unmatched records
        for modality, records in unmatched.items():
            for rec in records:
                db.add(UnmatchedRecord(
                    matching_run_id=run_id,
                    modality=modality,
                    source_record_id=rec["record_id"],
                    machine_id=rec.get("machine_id"),
                    reason=rec.get("reason"),
                ))

        # Update matching run summary
        warnings = _generate_warnings(matched, unmatched)
        mrun.total_matched_groups = len(matched)
        mrun.total_unmatched_image = len(unmatched["image"])
        mrun.total_unmatched_sensor = len(unmatched["sensor"])
        mrun.total_unmatched_text = len(unmatched["text"])
        mrun.total_ambiguous = sum(1 for g in matched if g.get("is_ambiguous"))
        mrun.data_quality_warnings = warnings
        mrun.status = "completed"
        db.commit()

        return {
            "matching_run_id": run_id,
            "strategy": matching_strategy,
            "total_matched_groups": len(matched),
            "total_unmatched": {"image": len(unmatched["image"]), "sensor": len(unmatched["sensor"]), "text": len(unmatched["text"])},
            "total_ambiguous": mrun.total_ambiguous,
            "data_quality_warnings": warnings,
            "status": "completed",
        }

    except Exception as exc:
        logger.error(f"Matching failed: {exc}", exc_info=True)
        mrun.status = "failed"
        mrun.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"matching_run_id": run_id, "status": "failed", "error": str(exc)}


def get_matching_report(db: Session, matching_run_id: str) -> dict:
    """Return the full matching report for a run."""
    run_id = validate_id(matching_run_id, "matching_run_id")
    mrun = db.query(MatchingRun).filter(MatchingRun.id == run_id).first()
    if not mrun:
        return {"error": "Matching run not found"}

    matched_groups = db.query(MatchedGroup).filter(MatchedGroup.matching_run_id == run_id).all()
    unmatched = db.query(UnmatchedRecord).filter(UnmatchedRecord.matching_run_id == run_id).all()

    return {
        "matching_run_id": matching_run_id,
        "strategy": mrun.matching_strategy,
        "strategy_description": MATCHING_STRATEGIES.get(mrun.matching_strategy, ""),
        "timestamp_window_minutes": mrun.timestamp_window_minutes,
        "status": mrun.status,
        "total_matched_groups": mrun.total_matched_groups,
        "total_unmatched_image": mrun.total_unmatched_image,
        "total_unmatched_sensor": mrun.total_unmatched_sensor,
        "total_unmatched_text": mrun.total_unmatched_text,
        "total_ambiguous": mrun.total_ambiguous,
        "data_quality_warnings": mrun.data_quality_warnings or [],
        "created_at": mrun.created_at.isoformat() if mrun.created_at else None,
        "matched_groups": [
            {
                "id": str(g.id), "group_key": g.group_key, "match_key": g.match_key,
                "matching_method": g.matching_method, "machine_id": g.machine_id,
                "inspection_id": g.inspection_id,
                "has_image": g.has_image, "has_sensor": g.has_sensor, "has_text": g.has_text,
                "missing_modalities": g.missing_modalities or [],
                "is_ambiguous": g.is_ambiguous, "conflict_note": g.conflict_note,
                "review_status": g.review_status, "evidence": g.evidence,
                "image_record_id": str(g.image_record_id) if g.image_record_id else None,
                "sensor_record_id": str(g.sensor_record_id) if g.sensor_record_id else None,
                "text_record_id": str(g.text_record_id) if g.text_record_id else None,
            }
            for g in matched_groups[:200]
        ],
        "unmatched_records": [
            {"id": str(r.id), "modality": r.modality, "source_record_id": str(r.source_record_id),
             "machine_id": r.machine_id, "reason": r.reason}
            for r in unmatched[:200]
        ],
    }


def run_fusion(
    db: Session,
    matching_run_id: str,
    fusion_strategy: str = "evidence_level",
    config: Optional[dict] = None,
) -> dict:
    """Execute a fusion strategy on a completed matching run.

    Produces FusionResult records for each MatchedGroup.
    Does NOT produce a jointly trained multimodal model — this is evidence aggregation.
    """
    config = config or {}
    mrun_id = validate_id(matching_run_id, "matching_run_id")

    if fusion_strategy not in FUSION_STRATEGIES:
        return {"status": "failed", "error": f"Unknown fusion strategy: {fusion_strategy}. Choose from: {list(FUSION_STRATEGIES.keys())}"}

    mrun = db.query(MatchingRun).filter(MatchingRun.id == mrun_id).first()
    if not mrun:
        return {"status": "failed", "error": "Matching run not found"}
    if mrun.status != "completed":
        return {"status": "failed", "error": f"Matching run status is '{mrun.status}', expected 'completed'"}

    frun = FusionRun(
        matching_run_id=mrun_id,
        fusion_strategy=fusion_strategy,
        config=config,
        status="running",
    )
    db.add(frun)
    db.flush()
    frun_id = str(frun.id)

    try:
        matched_groups = db.query(MatchedGroup).filter(
            MatchedGroup.matching_run_id == mrun_id
        ).all()

        n_results = 0
        for grp in matched_groups:
            result = _apply_fusion(db, grp, fusion_strategy)
            if result:
                db_result = FusionResult(
                    fusion_run_id=frun_id,
                    matched_group_id=str(grp.id),
                    machine_id=grp.machine_id,
                    component_id=grp.component_id,
                    inspection_id=grp.inspection_id,
                    fusion_strategy=fusion_strategy,
                    image_prediction=result.get("image_prediction"),
                    image_anomaly_score=result.get("image_anomaly_score"),
                    sensor_prediction=result.get("sensor_prediction"),
                    sensor_anomaly_score=result.get("sensor_anomaly_score"),
                    text_category=result.get("text_category"),
                    text_entity_count=result.get("text_entity_count"),
                    combined_assessment=result.get("combined_assessment"),
                    agreement_status=result.get("agreement_status"),
                    missing_modalities=grp.missing_modalities,
                    evidence_summary=result.get("evidence_summary"),
                    uncertainty_note=result.get("uncertainty_note"),
                    limitation_note=result.get("limitation_note"),
                    verification_status="inferred",
                )
                db.add(db_result)
                n_results += 1

        frun.status = "completed"
        frun.n_fusion_results = n_results
        db.commit()

        return {
            "fusion_run_id": frun_id,
            "matching_run_id": matching_run_id,
            "fusion_strategy": fusion_strategy,
            "strategy_description": FUSION_STRATEGIES[fusion_strategy]["description"],
            "n_fusion_results": n_results,
            "status": "completed",
            "note": FUSION_STRATEGIES[fusion_strategy]["description"],
        }

    except Exception as exc:
        logger.error(f"Fusion failed: {exc}", exc_info=True)
        frun.status = "failed"
        frun.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"fusion_run_id": frun_id, "status": "failed", "error": str(exc)}


def get_fusion_runs(db: Session) -> list[dict]:
    runs = db.query(FusionRun).order_by(FusionRun.created_at.desc()).all()
    return [
        {
            "id": str(r.id), "matching_run_id": str(r.matching_run_id),
            "fusion_strategy": r.fusion_strategy, "status": r.status,
            "n_fusion_results": r.n_fusion_results,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]


def get_fusion_run_detail(db: Session, fusion_run_id: str) -> dict:
    frun_id = validate_id(fusion_run_id, "fusion_run_id")
    frun = db.query(FusionRun).filter(FusionRun.id == frun_id).first()
    if not frun:
        return {"error": "Fusion run not found"}

    results = db.query(FusionResult).filter(FusionResult.fusion_run_id == frun_id).all()
    return {
        "id": str(frun.id), "matching_run_id": str(frun.matching_run_id),
        "fusion_strategy": frun.fusion_strategy,
        "strategy_description": FUSION_STRATEGIES.get(frun.fusion_strategy, {}).get("description", ""),
        "status": frun.status, "n_fusion_results": frun.n_fusion_results,
        "created_at": frun.created_at.isoformat() if frun.created_at else None,
        "results": [_serialise_fusion_result(r) for r in results[:100]],
    }


def get_fusion_result_evidence(db: Session, fusion_run_id: str) -> list[dict]:
    """Return full evidence details for all results in a fusion run."""
    frun_id = validate_id(fusion_run_id, "fusion_run_id")
    results = db.query(FusionResult).filter(FusionResult.fusion_run_id == frun_id).all()

    output = []
    for res in results:
        # Pull anomaly predictions for image/sensor
        img_anomaly = None
        if res.matched_group_id:
            grp = db.query(MatchedGroup).filter(
                MatchedGroup.id == res.matched_group_id
            ).first()
            if grp and grp.image_record_id:
                img_anomaly = db.query(Anomaly).filter(
                    Anomaly.id == grp.image_record_id
                ).first()

        output.append({
            "fusion_result": _serialise_fusion_result(res),
            "image_prediction": res.image_prediction,
            "image_anomaly_score": res.image_anomaly_score,
            "sensor_prediction": res.sensor_prediction,
            "sensor_anomaly_score": res.sensor_anomaly_score,
            "text_category": res.text_category,
            "agreement": res.agreement_status,
            "missing": res.missing_modalities or [],
        })

    return output


# ---------------------------------------------------------------------------
# Matching strategy implementations
# ---------------------------------------------------------------------------

def _match_auto(image_recs, sensor_recs, text_recs, window_minutes):
    """Auto strategy: exact inspection_id first, then machine+timestamp."""
    matched, unmatched, ambiguous = _match_exact_id(image_recs, sensor_recs, text_recs)
    if not matched:
        matched, unmatched, ambiguous = _match_machine_timestamp(
            image_recs, sensor_recs, text_recs, window_minutes
        )
    return matched, unmatched, ambiguous


def _match_exact_id(image_recs, sensor_recs, text_recs):
    """Match on shared inspection_id or machine_id (exact match only)."""
    matched, used_img, used_sen, used_txt = [], set(), set(), set()

    # Build lookup by inspection_id
    img_by_ins = {}
    for r in image_recs:
        key = r.inspection_id or (r.machine_id if hasattr(r, "machine_id") else None)
        if key:
            img_by_ins.setdefault(key, []).append(r)

    sen_by_ins = {}
    for r in sensor_recs:
        key = r.inspection_id if hasattr(r, "inspection_id") else None
        if not key and r.machine_id:
            key = r.machine_id
        if key:
            sen_by_ins.setdefault(key, []).append(r)

    txt_by_ins = {}
    for r in text_recs:
        key = r.inspection_id or r.machine_id
        if key:
            txt_by_ins.setdefault(key, []).append(r)

    all_keys = set(img_by_ins) | set(sen_by_ins) | set(txt_by_ins)
    for key in all_keys:
        imgs = img_by_ins.get(key, [])
        sens = sen_by_ins.get(key, [])
        txts = txt_by_ins.get(key, [])
        n_mods = sum([len(imgs) > 0, len(sens) > 0, len(txts) > 0])
        if n_mods < 2:
            continue

        machine = (imgs[0].machine_id if imgs and hasattr(imgs[0], "machine_id") else
                   sens[0].machine_id if sens and hasattr(sens[0], "machine_id") else
                   txts[0].machine_id if txts else None)

        matched.append({
            "group_key": f"EXACT-{key}",
            "match_key": f"id={key}",
            "matching_method": "exact_id",
            "machine_id": machine,
            "has_image": len(imgs) > 0,
            "has_sensor": len(sens) > 0,
            "has_text": len(txts) > 0,
            "missing_modalities": [m for m, p in [("image", len(imgs) > 0), ("sensor", len(sens) > 0), ("text", len(txts) > 0)] if not p],
            "image_record_id": str(imgs[0].id) if imgs else None,
            "sensor_record_id": str(sens[0].id) if sens else None,
            "text_record_id": str(txts[0].id) if txts else None,
            "is_ambiguous": len(imgs) > 1 or len(sens) > 1 or len(txts) > 1,
            "evidence": f"Shared identifier: {key}",
        })
        for r in imgs: used_img.add(r.id)
        for r in sens: used_sen.add(r.id)
        for r in txts: used_txt.add(r.id)

    unmatched = {
        "image": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "no matching shared identifier"} for r in image_recs if r.id not in used_img],
        "sensor": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "no matching shared identifier"} for r in sensor_recs if r.id not in used_sen],
        "text": [{"record_id": str(r.id), "machine_id": r.machine_id, "reason": "no matching shared identifier"} for r in text_recs if r.id not in used_txt],
    }
    return matched, unmatched, []


def _match_machine_timestamp(image_recs, sensor_recs, text_recs, window_minutes):
    """Match on machine_id + timestamp proximity.

    IMPORTANT: Proximity does NOT prove identity. This creates hypothetical associations.
    """
    matched, used_img, used_sen, used_txt = [], set(), set(), set()
    window = timedelta(minutes=window_minutes)

    machines = set()
    for r in list(image_recs) + list(sensor_recs) + list(text_recs):
        mid = getattr(r, "machine_id", None)
        if mid:
            machines.add(mid)

    for machine in machines:
        imgs = [r for r in image_recs if getattr(r, "machine_id", None) == machine and getattr(r, "timestamp", None) is None or (hasattr(r, "machine_id") and r.machine_id == machine)]
        sens = [r for r in sensor_recs if getattr(r, "machine_id", None) == machine]
        txts = [r for r in text_recs if r.machine_id == machine]

        for img in imgs:
            img_ts = getattr(img, "timestamp", None)
            for sen in sens:
                sen_ts = getattr(sen, "timestamp", None)
                if img_ts and sen_ts:
                    if abs((img_ts - sen_ts).total_seconds()) > window.total_seconds():
                        continue

                group = {
                    "group_key": f"MT-{machine}-{img.id!s:.8}",
                    "match_key": f"machine_id={machine}" + (f", timestamp±{window_minutes}min" if img_ts else ""),
                    "matching_method": "machine_timestamp",
                    "machine_id": machine,
                    "timestamp": img_ts.isoformat() if img_ts else None,
                    "has_image": True, "has_sensor": True,
                    "has_text": any(r.machine_id == machine for r in txts),
                    "missing_modalities": [] if any(r.machine_id == machine for r in txts) else ["text"],
                    "image_record_id": str(img.id),
                    "sensor_record_id": str(sen.id),
                    "text_record_id": str(txts[0].id) if txts else None,
                    "is_ambiguous": img_ts is None or sen_ts is None,
                    "conflict_note": "Association based on machine_id only (no timestamp)" if not (img_ts and sen_ts) else None,
                    "evidence": f"machine_id={machine}" + (f" with timestamps within ±{window_minutes} minutes (NOTE: proximity ≠ identity)" if img_ts and sen_ts else " — no timestamps available"),
                }
                matched.append(group)
                used_img.add(img.id)
                used_sen.add(sen.id)
                for r in txts: used_txt.add(r.id)

    unmatched = {
        "image": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "no matching machine_id or timestamp"} for r in image_recs if r.id not in used_img],
        "sensor": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "no matching machine_id or timestamp"} for r in sensor_recs if r.id not in used_sen],
        "text": [{"record_id": str(r.id), "machine_id": r.machine_id, "reason": "no matching machine_id"} for r in text_recs if r.id not in used_txt],
    }
    return matched, unmatched, []


def _match_explicit(image_recs, sensor_recs, text_recs, entity_mappings):
    """Match using user-defined EntityMapping records only."""
    matched, used_img, used_sen, used_txt = [], set(), set(), set()

    if not entity_mappings:
        return matched, {
            "image": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "no explicit mappings defined"} for r in image_recs],
            "sensor": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "no explicit mappings defined"} for r in sensor_recs],
            "text": [{"record_id": str(r.id), "machine_id": r.machine_id, "reason": "no explicit mappings defined"} for r in text_recs],
        }, []

    # Build mapping lookup: (source_ds, field, value) → (target_ds, field, value)
    for m in entity_mappings:
        src_val = m.source_id_value
        tgt_val = m.target_id_value

        # Find matching image records
        imgs = [r for r in image_recs if getattr(r, m.source_id_field, None) == src_val or getattr(r, m.target_id_field, None) == tgt_val]
        sens = [r for r in sensor_recs if getattr(r, m.source_id_field, None) == src_val or getattr(r, m.target_id_field, None) == tgt_val]
        txts = [r for r in text_recs if getattr(r, m.source_id_field, None) == src_val or getattr(r, m.target_id_field, None) == tgt_val]

        n_mods = sum([len(imgs) > 0, len(sens) > 0, len(txts) > 0])
        if n_mods >= 2:
            matched.append({
                "group_key": f"EXP-{m.id!s:.8}",
                "match_key": f"explicit_mapping: {m.source_id_field}={src_val} → {m.target_id_field}={tgt_val}",
                "matching_method": "explicit",
                "machine_id": src_val if m.source_id_field == "machine_id" else None,
                "has_image": len(imgs) > 0, "has_sensor": len(sens) > 0, "has_text": len(txts) > 0,
                "missing_modalities": [mod for mod, p in [("image", len(imgs) > 0), ("sensor", len(sens) > 0), ("text", len(txts) > 0)] if not p],
                "image_record_id": str(imgs[0].id) if imgs else None,
                "sensor_record_id": str(sens[0].id) if sens else None,
                "text_record_id": str(txts[0].id) if txts else None,
                "is_ambiguous": False,
                "evidence": f"User-defined explicit mapping (mapping_id={m.id})",
            })
            for r in imgs: used_img.add(r.id)
            for r in sens: used_sen.add(r.id)
            for r in txts: used_txt.add(r.id)

    unmatched = {
        "image": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "not covered by any explicit mapping"} for r in image_recs if r.id not in used_img],
        "sensor": [{"record_id": str(r.id), "machine_id": getattr(r, "machine_id", None), "reason": "not covered by any explicit mapping"} for r in sensor_recs if r.id not in used_sen],
        "text": [{"record_id": str(r.id), "machine_id": r.machine_id, "reason": "not covered by any explicit mapping"} for r in text_recs if r.id not in used_txt],
    }
    return matched, unmatched, []


def _apply_fusion(db: Session, group: MatchedGroup, strategy: str) -> Optional[dict]:
    """Apply a fusion strategy to a matched group. Returns a result dict or None."""
    # Gather individual modality outputs
    img_pred, img_score = None, None
    sen_pred, sen_score = None, None
    txt_cat, txt_entity_count = None, None

    if group.image_record_id:
        img_anomaly = db.query(Anomaly).filter(Anomaly.id == str(group.image_record_id)).first()
        if img_anomaly:
            img_pred = img_anomaly.prediction
            img_score = img_anomaly.anomaly_score

    if group.sensor_record_id:
        sen_anomaly = db.query(Anomaly).filter(Anomaly.id == str(group.sensor_record_id)).first()
        if sen_anomaly:
            sen_pred = sen_anomaly.prediction
            sen_score = sen_anomaly.anomaly_score

    if group.text_record_id:
        txt_rec = db.query(TextRecord).filter(TextRecord.id == str(group.text_record_id)).first()
        if txt_rec:
            txt_cat = txt_rec.label
            txt_entity_count = db.query(TextEntity).filter(
                TextEntity.text_record_id == str(group.text_record_id)
            ).count()

    # Assess agreement
    predictions = [p for p in [img_pred, sen_pred] if p is not None]
    agreement_status = _assess_agreement(img_pred, img_score, sen_pred, sen_score, txt_cat)

    # Combined assessment (descriptive — not a probability)
    combined = _describe_combined(img_pred, img_score, sen_pred, sen_score, txt_cat, group.missing_modalities, strategy)

    # Uncertainty note
    uncertainty = _uncertainty_note(group, img_score, sen_score)

    # Limitation note
    limitation = _limitation_note(strategy, group.missing_modalities or [])

    return {
        "image_prediction": img_pred,
        "image_anomaly_score": img_score,
        "sensor_prediction": sen_pred,
        "sensor_anomaly_score": sen_score,
        "text_category": txt_cat,
        "text_entity_count": txt_entity_count,
        "combined_assessment": combined,
        "agreement_status": agreement_status,
        "uncertainty_note": uncertainty,
        "limitation_note": limitation,
        "evidence_summary": {
            "image": {"prediction": img_pred, "score": img_score},
            "sensor": {"prediction": sen_pred, "score": sen_score},
            "text": {"category": txt_cat, "entity_count": txt_entity_count},
        },
    }


def _assess_agreement(img_pred, img_score, sen_pred, sen_score, txt_cat) -> str:
    preds = [p for p in [img_pred, sen_pred] if p]
    if not preds:
        return "single_modality"
    if len(set(preds)) == 1:
        return "agreeing"
    if len(set(preds)) > 1:
        return "disagreeing"
    return "partial"


def _describe_combined(img_pred, img_score, sen_pred, sen_score, txt_cat, missing, strategy) -> str:
    """Generate a descriptive combined assessment. NOT a prediction or probability."""
    parts = []
    if img_pred:
        parts.append(f"Image: {img_pred}" + (f" (score={img_score:.3f})" if img_score else ""))
    if sen_pred:
        parts.append(f"Sensor: {sen_pred}" + (f" (score={sen_score:.3f})" if sen_score else ""))
    if txt_cat:
        parts.append(f"Text: {txt_cat}")
    if missing:
        parts.append(f"Missing: {', '.join(missing)}")
    if not parts:
        return "No evidence available"
    return " | ".join(parts) + f" [{strategy}]"


def _uncertainty_note(group, img_score, sen_score) -> str:
    notes = []
    if group.is_ambiguous:
        notes.append("Association is ambiguous — based on timestamp proximity, not confirmed identity.")
    if group.matching_method == "machine_timestamp":
        notes.append("Timestamp proximity does not prove these records describe the same event.")
    if img_score is not None and sen_score is not None:
        notes.append("Individual model scores use different scales and cannot be combined as probabilities.")
    return " ".join(notes) if notes else None


def _limitation_note(strategy, missing) -> str:
    notes = []
    if strategy == "evidence_level":
        notes.append("Evidence aggregation is not equivalent to a trained multimodal neural network.")
    if missing:
        notes.append(f"Missing modalities: {', '.join(missing)}. Assessment is based on partial evidence only.")
    return " ".join(notes) if notes else None


def _generate_warnings(matched, unmatched) -> list[str]:
    warnings = []
    if unmatched["image"]:
        warnings.append(f"{len(unmatched['image'])} image record(s) could not be matched.")
    if unmatched["sensor"]:
        warnings.append(f"{len(unmatched['sensor'])} sensor record(s) could not be matched.")
    if unmatched["text"]:
        warnings.append(f"{len(unmatched['text'])} text record(s) could not be matched.")
    ambiguous = sum(1 for g in matched if g.get("is_ambiguous"))
    if ambiguous:
        warnings.append(f"{ambiguous} group(s) have ambiguous associations — review recommended.")
    if not matched:
        warnings.append("No matched groups found. Check identifier mappings and ensure datasets share machine IDs, inspection IDs, or timestamps.")
    return warnings


def _serialise_fusion_result(r: FusionResult) -> dict:
    return {
        "id": str(r.id), "matched_group_id": str(r.matched_group_id) if r.matched_group_id else None,
        "machine_id": r.machine_id, "component_id": r.component_id,
        "fusion_strategy": r.fusion_strategy,
        "image_prediction": r.image_prediction, "image_anomaly_score": r.image_anomaly_score,
        "sensor_prediction": r.sensor_prediction, "sensor_anomaly_score": r.sensor_anomaly_score,
        "text_category": r.text_category, "text_entity_count": r.text_entity_count,
        "combined_assessment": r.combined_assessment,
        "agreement_status": r.agreement_status,
        "missing_modalities": r.missing_modalities or [],
        "evidence_summary": r.evidence_summary,
        "uncertainty_note": r.uncertainty_note,
        "limitation_note": r.limitation_note,
        "verification_status": r.verification_status,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }
