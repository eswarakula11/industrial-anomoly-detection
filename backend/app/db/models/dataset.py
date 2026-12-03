"""Dataset-related models."""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Text, DateTime, ForeignKey, Boolean, JSON
from sqlalchemy.orm import relationship
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(GUID, primary_key=True, default=new_uuid)
    name = Column(String(255), nullable=False)
    type = Column(String(50), nullable=False)  # image, sensor, text, multimodal, document
    description = Column(Text, nullable=True)
    status = Column(String(50), default="uploaded")  # uploaded, mapped, analyzed
    n_records = Column(Integer, default=0)
    n_files = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    files = relationship("DatasetFile", back_populates="dataset", cascade="all, delete-orphan")
    columns = relationship("DatasetColumn", back_populates="dataset", cascade="all, delete-orphan")
    mappings = relationship("DatasetMapping", back_populates="dataset", cascade="all, delete-orphan")


class DatasetFile(Base):
    __tablename__ = "dataset_files"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    filename = Column(String(500), nullable=False)
    original_filename = Column(String(500), nullable=False)
    filepath = Column(String(1000), nullable=False)
    file_type = Column(String(50), nullable=False)
    file_size = Column(Integer, nullable=False)
    checksum = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="files")


class DatasetColumn(Base):
    __tablename__ = "dataset_columns"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    column_name = Column(String(255), nullable=False)
    dtype = Column(String(50), nullable=False)
    n_missing = Column(Integer, default=0)
    n_unique = Column(Integer, default=0)
    sample_values = Column(JSON, nullable=True)
    suggested_role = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="columns")


class DatasetMapping(Base):
    __tablename__ = "dataset_mappings"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(100), nullable=False)
    column_name = Column(String(255), nullable=False)
    is_custom = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="mappings")


class DatasetValidationResult(Base):
    """Stores validation results for a dataset — missing values, duplicates, errors, warnings."""

    __tablename__ = "dataset_validation_results"

    id = Column(GUID, primary_key=True, default=new_uuid)
    dataset_id = Column(GUID, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    n_total_records = Column(Integer, default=0)
    n_valid_records = Column(Integer, default=0)
    n_invalid_records = Column(Integer, default=0)
    n_missing_values = Column(Integer, default=0)
    n_duplicates = Column(Integer, default=0)
    n_empty_images = Column(Integer, default=0)
    n_corrupted_images = Column(Integer, default=0)
    n_empty_text = Column(Integer, default=0)
    errors = Column(JSON, nullable=True)   # list of {field, message, severity, record_ids}
    warnings = Column(JSON, nullable=True) # list of {field, message, record_ids}
    created_at = Column(DateTime, default=datetime.utcnow)


class ModalityMatchingResult(Base):
    """Stores multimodal record matching results between datasets."""

    __tablename__ = "modality_matching_results"

    id = Column(GUID, primary_key=True, default=new_uuid)
    primary_dataset_id = Column(GUID, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    image_dataset_id = Column(GUID, nullable=True)
    sensor_dataset_id = Column(GUID, nullable=True)
    text_dataset_id = Column(GUID, nullable=True)
    matching_strategy = Column(String(100), nullable=False)  # inspection_id, machine_timestamp, auto
    timestamp_window_minutes = Column(Integer, default=30)
    total_matched_groups = Column(Integer, default=0)
    total_unmatched_image = Column(Integer, default=0)
    total_unmatched_sensor = Column(Integer, default=0)
    total_unmatched_text = Column(Integer, default=0)
    matched_groups = Column(JSON, nullable=True)  # list of group dicts
    data_quality_warnings = Column(JSON, nullable=True)  # list of warning strings
    created_at = Column(DateTime, default=datetime.utcnow)
