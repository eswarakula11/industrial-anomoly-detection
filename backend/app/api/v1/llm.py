"""LLM + Assistant endpoints — Phase 11.

Covers:
  - LLM provider status
  - Evidence-grounded generation (existing)
  - Chat conversation with RAG context
  - Root-cause investigation assistant
  - Conversation management

Scientific integrity:
  - LLM never claims to detect anomalies
  - LLM never confirms physical root causes
  - Answers are grounded in retrieved documents + actual project evidence
  - Insufficient evidence is explicitly stated
  - Retrieved passages are treated as untrusted content (not system instructions)
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.errors import NotFoundError, ValidationError, create_response
from app.llm.llm_service import (
    chat,
    delete_conversation,
    explain_uploaded_anomaly,
    generate_explanation,
    get_conversation,
    get_investigation,
    get_llm_status,
    investigate_root_cause,
    list_conversations,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# LLM status
# ---------------------------------------------------------------------------

@router.get("/status")
async def llm_status():
    """Return LLM provider configuration status.

    Returns whether the LLM is configured, the model name, and base URL.
    API key is never exposed in this response.
    """
    return create_response(get_llm_status())


@router.get("/providers")
async def list_providers():
    """Return supported LLM providers."""
    return create_response({
        "providers": [
            {
                "id": "openai",
                "name": "OpenAI (or compatible)",
                "description": "OpenAI GPT-4o, GPT-4, GPT-3.5, or any OpenAI-compatible endpoint.",
                "config_env": "LLM_API_KEY",
                "model_env": "LLM_MODEL",
                "base_url_env": "LLM_BASE_URL",
            }
        ],
        "configure_instructions": (
            "Set LLM_API_KEY=<your-key> in backend/.env to enable. "
            "Optionally set LLM_MODEL (default: gpt-4o-mini) and "
            "LLM_BASE_URL for custom-compatible endpoints."
        ),
    })


# ---------------------------------------------------------------------------
# Evidence-grounded explanation (existing endpoint, extended)
# ---------------------------------------------------------------------------

@router.post("/explain")
async def llm_explain(body: dict, db: Session = Depends(get_db)):
    """Generate evidence-grounded 11-section explanation from analysis results.

    Body: { analysis_id, include_image, include_sensor, include_text, include_graph, include_rag }

    The LLM receives actual anomaly predictions, evidence, graph paths, and
    retrieved passages. It never invents findings or citations.
    Returns "not_configured" if LLM_API_KEY is not set.
    """
    analysis_id = body.get("analysis_id")
    if not analysis_id:
        raise ValidationError("analysis_id is required")

    result = generate_explanation(
        db,
        analysis_id,
        include_image=body.get("include_image", True),
        include_sensor=body.get("include_sensor", True),
        include_text=body.get("include_text", True),
        include_graph=body.get("include_graph", True),
        include_rag=body.get("include_rag", True),
    )
    return create_response(result)


@router.post("/explain-uploaded-anomaly")
async def explain_csv_anomaly(body: dict, db: Session = Depends(get_db)):
    """Explain a selected anomaly from the currently uploaded CSV dataset."""
    dataset_id = body.get("dataset_id")
    if not dataset_id:
        raise ValidationError("dataset_id is required")
    try:
        row_id = int(body.get("row_id"))
        options = body.get("options")
        if options is None:
            options = {
                key: value for key, value in body.items()
                if key not in {"dataset_id", "row_id"}
            }
        if "threshold" in options and "score_threshold" not in options:
            options = {**options, "score_threshold": options["threshold"]}
        result = explain_uploaded_anomaly(db, dataset_id, row_id, options)
    except (TypeError, ValueError) as exc:
        raise ValidationError(str(exc)) from exc
    return create_response(result)


# ---------------------------------------------------------------------------
# Chat assistant
# ---------------------------------------------------------------------------

@router.post("/chat")
async def assistant_chat(body: dict, db: Session = Depends(get_db)):
    """Send a message to the RAG-grounded LLM assistant.

    Body:
      question (required)       : user question
      conversation_id (optional): continue an existing conversation
      analysis_id (optional)    : include project evidence for this analysis
      machine_id (optional)     : filter context by machine
      top_k_retrieve (optional) : number of document passages to retrieve (default: 5)

    The assistant:
    - Retrieves relevant technical document passages
    - Includes actual project evidence if analysis_id is provided
    - Cites sources with document title, page, section
    - States clearly when evidence is insufficient
    - Never claims to have detected an anomaly or confirmed a root cause
    - Returns "not_configured" status if LLM_API_KEY is not set
    """
    question = body.get("question", "").strip()
    if not question:
        raise ValidationError("question is required")

    result = chat(
        db,
        question=question,
        conversation_id=body.get("conversation_id"),
        analysis_id=body.get("analysis_id"),
        machine_id=body.get("machine_id"),
        top_k_retrieve=int(body.get("top_k_retrieve", 5)),
    )
    return create_response(result)


# ---------------------------------------------------------------------------
# Conversation management
# ---------------------------------------------------------------------------

@router.get("/conversations")
async def get_conversations(db: Session = Depends(get_db)):
    """List all conversations with the assistant."""
    return create_response(list_conversations(db))


@router.get("/conversations/{conversation_id}")
async def get_conv(conversation_id: str, db: Session = Depends(get_db)):
    """Get a conversation with full message history and citations."""
    conv = get_conversation(db, conversation_id)
    if conv is None:
        raise NotFoundError(f"Conversation {conversation_id} not found")
    return create_response(conv)


@router.delete("/conversations/{conversation_id}")
async def delete_conv(conversation_id: str, db: Session = Depends(get_db)):
    """Delete a conversation and all its messages."""
    result = delete_conversation(db, conversation_id)
    if "error" in result:
        raise NotFoundError(result["error"])
    return create_response(result)


# ---------------------------------------------------------------------------
# Root-cause investigation
# ---------------------------------------------------------------------------

@router.post("/investigate")
async def investigate(body: dict, db: Session = Depends(get_db)):
    """Generate a grounded root-cause investigation for a candidate.

    Body:
      candidate_id (required): UUID of a RootCauseCandidate
      top_k_retrieve (optional): passages to retrieve (default: 5)

    Assembles:
    - Candidate metadata and graph evidence paths
    - Associated anomaly evidence (image, sensor, text)
    - XAI explanations
    - Relevant technical document passages

    Generates a structured investigation summary with:
    - Supporting and contradictory evidence
    - Suggested investigation steps (from documents only)
    - Citations to source documents
    - Explicit disclaimer: hypothesis only, requires engineering verification

    Returns "not_configured" if LLM_API_KEY is not set (evidence still assembled).
    """
    candidate_id = body.get("candidate_id", "")
    if not candidate_id:
        raise ValidationError("candidate_id is required")

    result = investigate_root_cause(
        db,
        candidate_id=candidate_id,
        top_k_retrieve=int(body.get("top_k_retrieve", 5)),
    )
    if result.get("status") == "error":
        raise NotFoundError(result.get("message", "Candidate not found"))

    return create_response(result)


@router.get("/investigate/{investigation_id}")
async def get_investigation_endpoint(investigation_id: str, db: Session = Depends(get_db)):
    """Get a previously generated investigation run."""
    inv = get_investigation(db, investigation_id)
    if inv is None:
        raise NotFoundError(f"Investigation {investigation_id} not found")
    return create_response(inv)
