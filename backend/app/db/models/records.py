"""Data record models: image, sensor, text records and text entities."""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class ImageRecord(Base):
    __tablename__ = "image_records"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=False)
    source_record_id = Column(String(255), nullable=True, index=True)
    filename = Column(String(500), nullable=False)
    filepath = Column(String(1000), nullable=False)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    channels = Column(Integer, nullable=True)
    label = Column(String(255), nullable=True)
    inspection_id = Column(String(255), nullable=True, index=True)
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    timestamp = Column(DateTime, nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class SensorRecord(Base):
    __tablename__ = "sensor_records"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=False)
    source_record_id = Column(String(255), nullable=True, index=True)
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    sensor_id = Column(String(255), nullable=True, index=True)
    timestamp = Column(DateTime, nullable=True, index=True)
    sensor_values = Column(JSON, nullable=True)
    label = Column(Integer, nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class TextRecord(Base):
    __tablename__ = "text_records"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=False)
    source_record_id = Column(String(255), nullable=True, index=True)
    text_content = Column(Text, nullable=False)
    text_length = Column(Integer, nullable=True)
    label = Column(String(255), nullable=True)
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    inspection_id = Column(String(255), nullable=True, index=True)
    timestamp = Column(DateTime, nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    entities = relationship("TextEntity", back_populates="text_record", cascade="all, delete-orphan")


class TextEntity(Base):
    __tablename__ = "text_entities"

    id = Column(GUID, primary_key=True, default=new_uuid)
    text_record_id = Column(GUID, ForeignKey("text_records.id", ondelete="CASCADE"), nullable=False)
    entity_type = Column(String(100), nullable=False)
    entity_text = Column(String(500), nullable=False)
    span_start = Column(Integer, nullable=True)
    span_end = Column(Integer, nullable=True)
    confidence = Column(Float, nullable=True)
    # Phase 6: Review and provenance tracking
    review_status = Column(String(50), default="unreviewed")  # unreviewed, user_corrected, user_confirmed, rejected
    extraction_method = Column(String(50), default="regex")   # regex, transformer, user_added
    source_evidence = Column(Text, nullable=True)              # original text span containing the entity
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    text_record = relationship("TextRecord", back_populates="entities")
    annotations = relationship("TextAnnotation", back_populates="entity", cascade="all, delete-orphan")


class TextRelationship(Base):
    """Extracted relationships between entities (e.g., machine EXPERIENCED symptom)."""

    __tablename__ = "text_relationships"

    id = Column(GUID, primary_key=True, default=new_uuid)
    text_record_id = Column(GUID, ForeignKey("text_records.id", ondelete="CASCADE"), nullable=False)
    source_entity_id = Column(GUID, ForeignKey("text_entities.id", ondelete="CASCADE"), nullable=False)
    target_entity_id = Column(GUID, ForeignKey("text_entities.id", ondelete="CASCADE"), nullable=False)
    relation_type = Column(String(100), nullable=False)  # EXPERIENCED, IDENTIFIED, ASSOCIATED_WITH, ADDRESSED, REPLACED_BY
    evidence = Column(Text, nullable=True)               # text span supporting the relation
    confidence = Column(Float, nullable=True)
    review_status = Column(String(50), default="unreviewed")
    extraction_method = Column(String(50), default="rule_based")
    created_at = Column(DateTime, default=datetime.utcnow)


class TextAnnotation(Base):
    """User annotations on extracted entities — corrections, confirmations, rejections."""

    __tablename__ = "text_annotations"

    id = Column(GUID, primary_key=True, default=new_uuid)
    entity_id = Column(GUID, ForeignKey("text_entities.id", ondelete="CASCADE"), nullable=False)
    action = Column(String(50), nullable=False)  # confirm, correct, reject, add
    original_entity_type = Column(String(100), nullable=True)
    original_entity_text = Column(String(500), nullable=True)
    corrected_entity_type = Column(String(100), nullable=True)
    corrected_entity_text = Column(String(500), nullable=True)
    user_note = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    entity = relationship("TextEntity", back_populates="annotations")
