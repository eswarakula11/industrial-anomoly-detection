"""ML model run and experiment tracking models."""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, Text, DateTime, JSON
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class ModelRun(Base):
    __tablename__ = "model_runs"

    id = Column(GUID, primary_key=True, default=new_uuid)
    model_name = Column(String(255), nullable=False)
    model_type = Column(String(100), nullable=False)
    task = Column(String(100), nullable=True)
    dataset_ids = Column(JSON, nullable=True)
    config = Column(JSON, nullable=True)
    status = Column(String(50), default="pending")
    progress = Column(Float, default=0.0)
    n_records_processed = Column(Integer, default=0)
    n_records_total = Column(Integer, default=0)
    model_path = Column(String(1000), nullable=True)
    metrics = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(GUID, primary_key=True, default=new_uuid)
    experiment_type = Column(String(100), nullable=False)
    model_name = Column(String(255), nullable=False)
    dataset_ids = Column(JSON, nullable=True)
    config = Column(JSON, nullable=True)
    status = Column(String(50), default="pending")
    metrics = Column(JSON, nullable=True)
    train_history = Column(JSON, nullable=True)
    split_method = Column(String(100), nullable=True)
    split_ratio = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
