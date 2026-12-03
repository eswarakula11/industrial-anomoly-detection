"""Multimodal fusion database models (Phase 7).

Tables:
- entity_mappings        — user-defined ID mappings across datasets
- matching_runs          — a single execution of the matching pipeline
- matched_groups         — groups of records matched across modalities
- unmatched_records      — records that could not be matched
- evidence_items         — normalised evidence from individual modalities
- fusion_runs            — a single execution of a fusion strategy
- fusion_results         — machine/component/event-level fusion outputs
- fusion_evidence_links  — links between a fusion result and its evidence items
"""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, Text, DateTime, ForeignKey, Boolean, JSON
from sqlalchemy.orm import relationship
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class EntityMapping(Base):
    """User-defined identifier mapping between records in different datasets.

    Allows users to explicitly state that machine_id="PUMP-01" in sensor dataset
    corresponds to machine_id="P001" in image dataset.
    """

    __tablename__ = "entity_mappings"

    id = Column(GUID, primary_key=True, default=new_uuid)
    name = Column(String(255), nullable=True)                 # human label
    source_dataset_id = Column(GUID, nullable=False)
    source_id_field = Column(String(100), nullable=False)     # column role, e.g. "machine_id"
    source_id_value = Column(String(255), nullable=False)
    target_dataset_id = Column(GUID, nullable=False)
    target_id_field = Column(String(100), nullable=False)
    target_id_value = Column(String(255), nullable=False)
    created_by = Column(String(100), default="user")
    created_at = Column(DateTime, default=datetime.utcnow)


class MatchingRun(Base):
    """A single execution of the record-matching pipeline across modalities."""

    __tablename__ = "matching_runs"

    id = Column(GUID, primary_key=True, default=new_uuid)
    image_dataset_id = Column(GUID, nullable=True)
    sensor_dataset_id = Column(GUID, nullable=True)
    text_dataset_id = Column(GUID, nullable=True)
    image_analysis_id = Column(GUID, nullable=True)   # optional: which image analysis to draw from
    sensor_analysis_id = Column(GUID, nullable=True)
    text_analysis_id = Column(GUID, nullable=True)
    matching_strategy = Column(String(100), nullable=False)   # exact_id, machine_timestamp, explicit, auto
    timestamp_window_minutes = Column(Integer, default=30)
    status = Column(String(50), default="completed")          # running, completed, failed
    total_matched_groups = Column(Integer, default=0)
    total_unmatched_image = Column(Integer, default=0)
    total_unmatched_sensor = Column(Integer, default=0)
    total_unmatched_text = Column(Integer, default=0)
    total_ambiguous = Column(Integer, default=0)
    data_quality_warnings = Column(JSON, nullable=True)
    config = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    matched_groups = relationship("MatchedGroup", back_populates="matching_run", cascade="all, delete-orphan")
    unmatched_records = relationship("UnmatchedRecord", back_populates="matching_run", cascade="all, delete-orphan")


class MatchedGroup(Base):
    """A group of records from different modalities matched to the same machine/event."""

    __tablename__ = "matched_groups"

    id = Column(GUID, primary_key=True, default=new_uuid)
    matching_run_id = Column(GUID, ForeignKey("matching_runs.id", ondelete="CASCADE"), nullable=False)
    group_key = Column(String(255), nullable=False)           # e.g. "INS-001" or "PUMP-01@2024-01-15"
    match_key = Column(String(500), nullable=True)            # human-readable match description
    matching_method = Column(String(100), nullable=False)     # inspection_id, machine_timestamp, explicit
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    inspection_id = Column(String(255), nullable=True)
    timestamp = Column(DateTime, nullable=True)
    # Record IDs from each modality (NULL if that modality is absent)
    image_record_id = Column(GUID, nullable=True)
    sensor_record_id = Column(GUID, nullable=True)
    text_record_id = Column(GUID, nullable=True)
    # Which modalities are present
    has_image = Column(Boolean, default=False)
    has_sensor = Column(Boolean, default=False)
    has_text = Column(Boolean, default=False)
    missing_modalities = Column(JSON, nullable=True)          # list of absent modality names
    # Association quality
    confidence = Column(Float, nullable=True)                 # NULL when based solely on exact match
    is_ambiguous = Column(Boolean, default=False)
    conflict_note = Column(Text, nullable=True)               # describe identifier conflicts
    review_status = Column(String(50), default="unreviewed")  # unreviewed, confirmed, rejected
    evidence = Column(Text, nullable=True)                    # what fields were used to form this group
    created_at = Column(DateTime, default=datetime.utcnow)

    matching_run = relationship("MatchingRun", back_populates="matched_groups")


class UnmatchedRecord(Base):
    """A record that could not be matched to any group."""

    __tablename__ = "unmatched_records"

    id = Column(GUID, primary_key=True, default=new_uuid)
    matching_run_id = Column(GUID, ForeignKey("matching_runs.id", ondelete="CASCADE"), nullable=False)
    modality = Column(String(50), nullable=False)             # image, sensor, text
    source_record_id = Column(GUID, nullable=False)           # FK to the actual record table
    machine_id = Column(String(255), nullable=True)
    reason = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    matching_run = relationship("MatchingRun", back_populates="unmatched_records")


class EvidenceItem(Base):
    """A normalised evidence item from a single modality, for use in fusion.

    Preserves full provenance while providing a common structure.
    """

    __tablename__ = "evidence_items"

    id = Column(GUID, primary_key=True, default=new_uuid)
    matched_group_id = Column(GUID, ForeignKey("matched_groups.id", ondelete="CASCADE"), nullable=False)
    modality = Column(String(50), nullable=False)             # image, sensor, text
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    inspection_id = Column(String(255), nullable=True)
    source_dataset_id = Column(GUID, nullable=True)
    source_record_id = Column(GUID, nullable=True)            # FK to image_records / sensor_records / text_records
    source_analysis_id = Column(GUID, nullable=True)          # FK to model_runs
    timestamp = Column(DateTime, nullable=True)
    # What was observed / predicted
    observation_type = Column(String(100), nullable=True)     # e.g. "anomaly_detection", "entity_extraction"
    observation_value = Column(Text, nullable=True)           # prediction label or entity text
    model_score = Column(Float, nullable=True)                # raw model output value
    model_score_semantics = Column(String(200), nullable=True) # e.g. "anomaly_score [0,1], higher=more anomalous"
    model_name = Column(String(255), nullable=True)
    source_file = Column(String(500), nullable=True)
    provenance = Column(Text, nullable=True)                  # how this evidence was derived
    verification_status = Column(String(50), default="inferred")  # verified, inferred, hypothetical
    created_at = Column(DateTime, default=datetime.utcnow)


class FusionRun(Base):
    """A single execution of a fusion strategy on a matching run."""

    __tablename__ = "fusion_runs"

    id = Column(GUID, primary_key=True, default=new_uuid)
    matching_run_id = Column(GUID, ForeignKey("matching_runs.id"), nullable=False)
    fusion_strategy = Column(String(100), nullable=False)     # evidence_level, late_decision, early_feature
    config = Column(JSON, nullable=True)
    status = Column(String(50), default="completed")
    n_fusion_results = Column(Integer, default=0)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    fusion_results = relationship("FusionResult", back_populates="fusion_run", cascade="all, delete-orphan")


class FusionResult(Base):
    """A machine/component/event-level fusion output."""

    __tablename__ = "fusion_results"

    id = Column(GUID, primary_key=True, default=new_uuid)
    fusion_run_id = Column(GUID, ForeignKey("fusion_runs.id", ondelete="CASCADE"), nullable=False)
    matched_group_id = Column(GUID, ForeignKey("matched_groups.id"), nullable=True)
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    inspection_id = Column(String(255), nullable=True)
    fusion_strategy = Column(String(100), nullable=False)
    # Individual modality results (preserved, not overwritten)
    image_prediction = Column(String(100), nullable=True)
    image_anomaly_score = Column(Float, nullable=True)
    sensor_prediction = Column(String(100), nullable=True)
    sensor_anomaly_score = Column(Float, nullable=True)
    text_category = Column(String(100), nullable=True)
    text_entity_count = Column(Integer, nullable=True)
    # Fusion assessment
    combined_assessment = Column(String(200), nullable=True)  # descriptive, NOT a probability
    agreement_status = Column(String(50), nullable=True)      # agreeing, disagreeing, partial, single_modality
    missing_modalities = Column(JSON, nullable=True)
    evidence_summary = Column(JSON, nullable=True)            # {image: {...}, sensor: {...}, text: {...}}
    uncertainty_note = Column(Text, nullable=True)
    limitation_note = Column(Text, nullable=True)
    # Provenance
    verification_status = Column(String(50), default="inferred")
    created_at = Column(DateTime, default=datetime.utcnow)

    fusion_run = relationship("FusionRun", back_populates="fusion_results")

    evidence_links = relationship(
        "FusionEvidenceLink", back_populates="fusion_result", cascade="all, delete-orphan"
    )


class FusionEvidenceLink(Base):
    """Links a fusion result to a specific evidence item."""

    __tablename__ = "fusion_evidence_links"

    id = Column(GUID, primary_key=True, default=new_uuid)
    fusion_result_id = Column(GUID, ForeignKey("fusion_results.id", ondelete="CASCADE"), nullable=False)
    evidence_item_id = Column(GUID, ForeignKey("evidence_items.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(100), nullable=True)  # supporting, contradicting, missing
    created_at = Column(DateTime, default=datetime.utcnow)

    fusion_result = relationship("FusionResult", back_populates="evidence_links")
