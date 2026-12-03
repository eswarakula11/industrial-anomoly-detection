"""RAG document and retrieval models."""

from datetime import datetime
from sqlalchemy import Column, String, Integer, Float, Text, DateTime, ForeignKey, LargeBinary, JSON
from sqlalchemy.orm import relationship
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class Document(Base):
    __tablename__ = "documents"

    id = Column(GUID, primary_key=True, default=new_uuid)
    title = Column(String(500), nullable=False)
    source_file = Column(String(1000), nullable=False)
    file_type = Column(String(50), nullable=False)
    n_pages = Column(Integer, nullable=True)
    n_chunks = Column(Integer, default=0)
    n_tokens = Column(Integer, nullable=True)
    # Extended Phase 11 fields
    dataset_id = Column(GUID, nullable=True, index=True)
    document_type = Column(String(100), nullable=True)   # manual, procedure, spec, ...
    status = Column(String(50), default="indexed")       # indexed, failed, processing
    error_message = Column(Text, nullable=True)
    chunk_config = Column(JSON, nullable=True)           # {chunk_size, overlap, strategy}
    embedding_model = Column(String(255), nullable=True)
    ingested_at = Column(DateTime, default=datetime.utcnow)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(GUID, primary_key=True, default=new_uuid)
    document_id = Column(GUID, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    page = Column(Integer, nullable=True)
    section = Column(String(255), nullable=True)
    token_count = Column(Integer, nullable=True)
    embedding = Column(LargeBinary, nullable=True)
    faiss_index = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")


class RetrievalResult(Base):
    __tablename__ = "retrieval_results"

    id = Column(GUID, primary_key=True, default=new_uuid)
    query = Column(Text, nullable=False)
    retrieved_chunks = Column(JSON, nullable=True)
    top_k = Column(Integer, nullable=True)
    # Extended Phase 11 fields
    retrieval_method = Column(String(50), default="semantic")
    filters_applied = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Conversation(Base):
    """Persistent chat conversation with the LLM assistant."""

    __tablename__ = "conversations"

    id = Column(GUID, primary_key=True, default=new_uuid)
    title = Column(String(500), nullable=True)      # auto-generated from first message
    analysis_id = Column(GUID, nullable=True)       # optional: linked to a specific analysis
    machine_id = Column(String(255), nullable=True)
    n_messages = Column(Integer, default=0)
    last_message_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    messages = relationship("ConversationMessage", back_populates="conversation",
                            cascade="all, delete-orphan", order_by="ConversationMessage.created_at")


class ConversationMessage(Base):
    """A single message in a conversation."""

    __tablename__ = "conversation_messages"

    id = Column(GUID, primary_key=True, default=new_uuid)
    conversation_id = Column(GUID, ForeignKey("conversations.id", ondelete="CASCADE"),
                             nullable=False, index=True)
    role = Column(String(20), nullable=False)       # user | assistant | system
    content = Column(Text, nullable=False)
    retrieved_chunks = Column(JSON, nullable=True)  # list of chunk dicts used as context
    citations = Column(JSON, nullable=True)         # [{doc_title, page, section, source_file, chunk_id}]
    llm_model = Column(String(255), nullable=True)
    token_usage = Column(JSON, nullable=True)       # {prompt_tokens, completion_tokens, total_tokens}
    created_at = Column(DateTime, default=datetime.utcnow)

    conversation = relationship("Conversation", back_populates="messages")


class InvestigationRun(Base):
    """A root-cause investigation assisted by LLM + RAG."""

    __tablename__ = "investigation_runs"

    id = Column(GUID, primary_key=True, default=new_uuid)
    candidate_id = Column(GUID, nullable=True, index=True)      # RootCauseCandidate.id
    analysis_id = Column(GUID, nullable=True, index=True)
    status = Column(String(50), default="pending")              # pending, completed, failed
    # Assembled evidence
    image_evidence = Column(JSON, nullable=True)
    sensor_evidence = Column(JSON, nullable=True)
    text_evidence = Column(JSON, nullable=True)
    xai_evidence = Column(JSON, nullable=True)
    graph_paths = Column(JSON, nullable=True)
    retrieved_passages = Column(JSON, nullable=True)
    # LLM output
    llm_model = Column(String(255), nullable=True)
    investigation_summary = Column(Text, nullable=True)
    supporting_evidence = Column(JSON, nullable=True)
    contradictory_evidence = Column(JSON, nullable=True)
    missing_evidence = Column(JSON, nullable=True)
    suggested_steps = Column(JSON, nullable=True)
    citations = Column(JSON, nullable=True)
    # Metadata
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
