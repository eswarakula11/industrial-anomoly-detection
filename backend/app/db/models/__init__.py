"""Database models package."""

from app.db.models.dataset import (
    Dataset, DatasetFile, DatasetColumn, DatasetMapping,
    DatasetValidationResult, ModalityMatchingResult,
)
from app.db.models.entity import Machine, Component, Sensor, Inspection
from app.db.models.records import (
    ImageRecord, SensorRecord, TextRecord, TextEntity,
    TextRelationship, TextAnnotation,
)
from app.db.models.analysis import (
    Anomaly, GraphNode, GraphEdge, RootCauseCandidate, RootCauseConfirmation,
    GraphBuildRun, GraphEdgeReview,
)
from app.db.models.ml import ModelRun, Experiment
from app.db.models.rag import Document, DocumentChunk, RetrievalResult, Conversation, ConversationMessage, InvestigationRun
from app.db.models.output import Explanation, Report
from app.db.models.fusion import (
    EntityMapping, MatchingRun, MatchedGroup, UnmatchedRecord,
    EvidenceItem, FusionRun, FusionResult, FusionEvidenceLink,
)

all_models = [
    Dataset, DatasetFile, DatasetColumn, DatasetMapping,
    DatasetValidationResult, ModalityMatchingResult,
    Machine, Component, Sensor, Inspection,
    ImageRecord, SensorRecord, TextRecord, TextEntity,
    TextRelationship, TextAnnotation,
    Anomaly, GraphNode, GraphEdge, RootCauseCandidate, RootCauseConfirmation,
    GraphBuildRun, GraphEdgeReview,
    ModelRun, Experiment,
    Document, DocumentChunk, RetrievalResult, Conversation, ConversationMessage, InvestigationRun,
    Explanation, Report,
    EntityMapping, MatchingRun, MatchedGroup, UnmatchedRecord,
    EvidenceItem, FusionRun, FusionResult, FusionEvidenceLink,
]

__all__ = [m.__name__ for m in all_models] + ["all_models"]
