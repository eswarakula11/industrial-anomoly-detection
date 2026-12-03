"""Output models: LLM explanations and reports."""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Text, DateTime, JSON
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class Explanation(Base):
    __tablename__ = "explanations"

    id = Column(GUID, primary_key=True, default=new_uuid)
    analysis_id = Column(GUID, nullable=True, index=True)
    llm_model = Column(String(255), nullable=True)
    prompt_context = Column(JSON, nullable=True)
    generated_text = Column(Text, nullable=True)
    structured_sections = Column(JSON, nullable=True)
    # Provenance (required by data-integrity steering)
    verification_status = Column(String(50), default="inferred")
    source_record_ids = Column(JSON, nullable=True)
    source_dataset_ids = Column(JSON, nullable=True)
    source_files = Column(JSON, nullable=True)
    retrieved_chunk_ids = Column(JSON, nullable=True)
    root_cause_candidate_ids = Column(JSON, nullable=True)
    evidence_summary = Column(JSON, nullable=True)  # {image: bool, sensor: bool, ...}
    created_at = Column(DateTime, default=datetime.utcnow)


class Report(Base):
    __tablename__ = "reports"

    id = Column(GUID, primary_key=True, default=new_uuid)
    report_type = Column(String(100), nullable=False)
    analysis_id = Column(GUID, nullable=True, index=True)
    format = Column(String(20), nullable=False)  # pdf, csv
    content_path = Column(String(1000), nullable=True)
    report_metadata = Column("report_metadata", JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
