"""API v1 router aggregator — includes all module routers."""

from fastapi import APIRouter
from app.api.v1 import (
    health,
    datasets,
    image,
    sensor,
    text,
    multimodal,
    fusion,
    graph,
    root_cause,
    gnn,
    explain,
    rag,
    llm,
    evaluation,
    reports,
    models,
    workflow,
)

api_router = APIRouter(prefix="/api")

# Include all module routers
api_router.include_router(health.router, tags=["health"])
api_router.include_router(datasets.router, prefix="/datasets", tags=["datasets"])
api_router.include_router(image.router, prefix="/image", tags=["image"])
api_router.include_router(sensor.router, prefix="/sensor", tags=["sensor"])
api_router.include_router(text.router, prefix="/text", tags=["text"])
api_router.include_router(multimodal.router, prefix="/multimodal", tags=["multimodal"])
api_router.include_router(fusion.router, prefix="/fusion", tags=["fusion"])
api_router.include_router(graph.router, prefix="/graph", tags=["graph"])
api_router.include_router(root_cause.router, prefix="/root-cause", tags=["root-cause"])
api_router.include_router(gnn.router, prefix="/gnn", tags=["gnn"])
api_router.include_router(explain.router, prefix="/explain", tags=["explain"])
api_router.include_router(rag.router, prefix="/rag", tags=["rag"])
api_router.include_router(llm.router, prefix="/llm", tags=["llm"])
# Phase 11: also expose llm/assistant routes at /assistant for spec compliance
api_router.include_router(llm.router, prefix="/assistant", tags=["assistant"])
api_router.include_router(evaluation.router, prefix="/evaluation", tags=["evaluation"])
api_router.include_router(reports.router, prefix="/reports", tags=["reports"])
api_router.include_router(models.router, prefix="/models", tags=["models"])
api_router.include_router(workflow.router, prefix="/workflow", tags=["workflow"])
