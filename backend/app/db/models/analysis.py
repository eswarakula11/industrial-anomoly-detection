"""Analysis result models: anomalies, graph nodes/edges, root-cause candidates."""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class Anomaly(Base):
    __tablename__ = "anomalies"

    id = Column(GUID, primary_key=True, default=new_uuid)
    source_type = Column(String(50), nullable=False)  # image, sensor, text, multimodal
    source_record_id = Column(String(255), nullable=True, index=True)
    analysis_id = Column(GUID, nullable=True, index=True)
    machine_id = Column(String(255), nullable=True, index=True)
    component_id = Column(String(255), nullable=True)
    prediction = Column(String(100), nullable=True)
    anomaly_score = Column(Float, nullable=True)
    confidence = Column(Float, nullable=True)
    model_name = Column(String(255), nullable=True)
    localization_path = Column(String(1000), nullable=True)
    gradcam_path = Column(String(1000), nullable=True)
    extra_data = Column(JSON, nullable=True)
    verification_status = Column(String(50), default="inferred")
    source_file = Column(String(500), nullable=True)
    timestamp = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class GraphNode(Base):
    __tablename__ = "graph_nodes"

    id = Column(GUID, primary_key=True, default=new_uuid)
    analysis_id = Column(GUID, nullable=True, index=True)
    node_id = Column(String(255), nullable=False, index=True)
    type = Column(String(100), nullable=False)
    label = Column(String(500), nullable=True)
    record_id = Column(String(255), nullable=True)
    source_dataset_id = Column(GUID, nullable=True)
    source_file = Column(String(500), nullable=True)
    timestamp = Column(DateTime, nullable=True)
    verification_status = Column(String(50), default="verified")
    confidence = Column(Float, nullable=True)
    prediction = Column(String(255), nullable=True)
    score = Column(Float, nullable=True)
    evidence = Column(Text, nullable=True)
    properties = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class GraphEdge(Base):
    __tablename__ = "graph_edges"

    id = Column(GUID, primary_key=True, default=new_uuid)
    analysis_id = Column(GUID, nullable=True, index=True)
    source_node_id = Column(GUID, ForeignKey("graph_nodes.id"), nullable=False)
    target_node_id = Column(GUID, ForeignKey("graph_nodes.id"), nullable=False)
    type = Column(String(100), nullable=False)
    verification_status = Column(String(50), default="verified")
    confidence = Column(Float, nullable=True)
    evidence = Column(Text, nullable=True)
    provenance = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class RootCauseCandidate(Base):
    __tablename__ = "root_cause_candidates"

    id = Column(GUID, primary_key=True, default=new_uuid)
    analysis_id = Column(GUID, nullable=True, index=True)
    node_id = Column(String(255), nullable=True, index=True)
    rank = Column(Integer, nullable=False)
    score = Column(Float, nullable=True)
    model_name = Column(String(255), nullable=True)
    supervision_type = Column(String(50), nullable=False, default="exploratory")
    verification_status = Column(String(50), nullable=False, default="hypothetical")
    candidate_description = Column(Text, nullable=True)
    machine_id = Column(String(255), nullable=True)
    component_id = Column(String(255), nullable=True)
    supporting_nodes = Column(JSON, nullable=True)
    evidence_paths = Column(JSON, nullable=True)
    source_records = Column(JSON, nullable=True)
    evidence = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    confirmations = relationship("RootCauseConfirmation", back_populates="candidate", cascade="all, delete-orphan")


class RootCauseConfirmation(Base):
    """Records when a hypothetical root cause is confirmed by physical/maintenance evidence."""

    __tablename__ = "root_cause_confirmations"

    id = Column(GUID, primary_key=True, default=new_uuid)
    candidate_id = Column(GUID, ForeignKey("root_cause_candidates.id", ondelete="CASCADE"), nullable=False)
    confirmed_by = Column(String(255), nullable=True)  # user who confirmed
    confirmed_at = Column(DateTime, default=datetime.utcnow)
    confirmation_evidence = Column(Text, nullable=False)  # mandatory: user must provide evidence text
    linked_record_id = Column(String(255), nullable=True)  # optional: link to a specific record
    created_at = Column(DateTime, default=datetime.utcnow)

    candidate = relationship("RootCauseCandidate", back_populates="confirmations")


class GraphBuildRun(Base):
    """Tracks a single knowledge graph construction run."""

    __tablename__ = "graph_build_runs"

    id = Column(GUID, primary_key=True, default=new_uuid)
    # Source references
    image_analysis_id = Column(GUID, nullable=True)
    sensor_analysis_id = Column(GUID, nullable=True)
    text_analysis_id = Column(GUID, nullable=True)
    fusion_run_id = Column(GUID, nullable=True)
    # Run metadata
    status = Column(String(50), default="running")       # running, completed, failed
    n_nodes_created = Column(Integer, default=0)
    n_edges_created = Column(Integer, default=0)
    n_nodes_updated = Column(Integer, default=0)
    n_duplicates_skipped = Column(Integer, default=0)
    warnings = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    config = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)


class GraphEdgeReview(Base):
    """User review of a graph edge — confirm, reject, or add justification."""

    __tablename__ = "graph_edge_reviews"

    id = Column(GUID, primary_key=True, default=new_uuid)
    edge_id = Column(GUID, ForeignKey("graph_edges.id", ondelete="CASCADE"), nullable=False)
    action = Column(String(50), nullable=False)           # confirm, reject, update
    previous_status = Column(String(50), nullable=True)
    new_status = Column(String(50), nullable=True)
    justification = Column(Text, nullable=False)          # mandatory: user must provide text
    reviewed_by = Column(String(100), default="user")
    created_at = Column(DateTime, default=datetime.utcnow)
