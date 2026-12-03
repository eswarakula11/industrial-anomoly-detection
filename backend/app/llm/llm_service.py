"""LLM service — generates evidence-grounded explanations using a configurable LLM.

The LLM receives actual anomaly predictions, evidence, graph paths, and retrieved passages.
It never invents findings or citations. If no LLM is configured, returns "not configured" state.
All DB queries use string-form IDs (GUID type stores VARCHAR(36)).
"""

import json
import logging
from typing import Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.id_helpers import validate_id
from app.db.models.analysis import Anomaly, RootCauseCandidate
from app.db.models.output import Explanation

logger = logging.getLogger("industrial_ai.llm")

SYSTEM_PROMPT = """You are an industrial anomaly analysis assistant.
Generate evidence-grounded explanations based ONLY on the provided data.
Do not invent findings, citations, or evidence. If evidence is missing, state so clearly.
Distinguish between model predictions, retrieved evidence, your interpretation, and suggested inspections.
Always label each section clearly."""


def generate_explanation(
    db: Session,
    analysis_id: str,
    include_image: bool = True,
    include_sensor: bool = True,
    include_text: bool = True,
    include_graph: bool = True,
    include_rag: bool = True,
) -> dict:
    """Generate an evidence-grounded LLM explanation."""
    if not settings.LLM_API_KEY:
        return {
            "status": "not_configured",
            "message": "LLM not configured. Set LLM_API_KEY in backend/.env to enable LLM explanations.",
            "analysis_id": analysis_id,
        }

    aid = validate_id(analysis_id, "analysis_id")
    context = _collect_evidence(db, aid, include_image, include_sensor, include_text, include_graph, include_rag)
    prompt = _build_prompt(context)

    try:
        generated_text = _call_llm(prompt)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return {"status": "error", "error": str(e), "analysis_id": analysis_id}

    # Build provenance
    anomalies = context.get("anomalies", [])
    candidates = context.get("root_causes", [])
    rag_passages = context.get("rag_passages", [])
    graph_paths = context.get("graph_paths", [])

    evidence_summary = {
        "image": any(a.get("type") == "image" for a in anomalies),
        "sensor": any(a.get("type") == "sensor" for a in anomalies),
        "text": any(a.get("type") == "text" for a in anomalies),
        "graph": len(graph_paths) > 0,
        "rag": len(rag_passages) > 0,
        "missing": [
            m for m, present in [
                ("image evidence", any(a.get("type") == "image" for a in anomalies)),
                ("sensor evidence", any(a.get("type") == "sensor" for a in anomalies)),
                ("text evidence", any(a.get("type") == "text" for a in anomalies)),
                ("document references", len(rag_passages) > 0),
            ] if not present
        ],
    }

    explanation = Explanation(
        analysis_id=aid,
        llm_model=settings.LLM_MODEL,
        prompt_context=context,
        generated_text=generated_text,
        verification_status="inferred",
        source_record_ids=[a.get("source_record_id") for a in anomalies if a.get("source_record_id")],
        source_dataset_ids=[],
        source_files=[a.get("source_file") for a in anomalies if a.get("source_file")],
        retrieved_chunk_ids=[p.get("chunk_id") for p in rag_passages if p.get("chunk_id")],
        root_cause_candidate_ids=[c.get("id") for c in candidates if c.get("id")],
        evidence_summary=evidence_summary,
    )
    db.add(explanation)
    db.commit()

    return {
        "status": "completed",
        "explanation_id": str(explanation.id),
        "llm_model": settings.LLM_MODEL,
        "generated_text": generated_text,
        "evidence_summary": evidence_summary,
    }


def explain_uploaded_anomaly(
    db: Session,
    dataset_id: str,
    row_id: int,
    options: dict | None = None,
) -> dict:
    """Explain a detected CSV record using backend-configured LLM credentials."""
    if not settings.LLM_API_KEY:
        return {
            "status": "not_configured",
            "message": (
                "LLM not configured. Set LLM_API_KEY in backend/.env "
                "to enable explanations."
            ),
        }

    from app.services.tabular_anomaly_service import (
        cache_dataset_detection,
        detect_dataset_anomalies,
        get_cached_dataset_detection,
        load_uploaded_frame,
        normalize_detection_options,
    )

    dataset_id = validate_id(dataset_id, "dataset_id")
    detection_options = normalize_detection_options(options)
    cached = get_cached_dataset_detection(db, dataset_id, detection_options)
    if cached is None:
        frame, filenames = load_uploaded_frame(db, dataset_id)
        result = detect_dataset_anomalies(frame, options=detection_options)
        cache_dataset_detection(db, dataset_id, detection_options, result, filenames)
        cached = get_cached_dataset_detection(db, dataset_id, detection_options)
    if cached is None:
        raise ValueError(
            f"No anomaly detection result is available for dataset {dataset_id}."
        )
    if row_id < 0 or row_id >= len(cached["records"]):
        raise ValueError(f"Row ID {row_id} does not exist in this dataset.")
    record = cached["records"][row_id]
    if record["prediction"] != "POTENTIAL ANOMALY":
        raise ValueError(
            f"Row {row_id} is currently classified as NORMAL at score threshold "
            f"{detection_options['score_threshold']}."
        )

    context = {
        "dataset_id": dataset_id,
        "source_files": cached["source_files"],
        "row_id": row_id,
        "prediction": record["prediction"],
        "anomaly_score": record["score"],
        "options": detection_options,
        "record": record["row"],
        "unusual_features": record["important_features"],
        "typical_feature_values": cached["feature_baselines"],
        "detection_methods": record["detection_methods"],
        "method_scores": record["method_scores"],
        "reasons": record["reason"],
        "selected_methods": cached["selected_methods"],
    }
    prompt = f"""Explain this potential industrial anomaly using only the supplied dataset
evidence.
The detector identifies unusual measurements, not confirmed machine failures.
Clearly separate observed values from hypotheses. Do not claim a confirmed physical fault.

Evidence:
{json.dumps(context, indent=2, default=str)}

Cover:
1. Why the record was flagged, its score, and the selected detector rules that contributed.
2. Which unusual features contributed and how they differ from typical dataset values.
3. Whether the pattern differs from normal records, using only the supplied values.
4. Plausible industrial causes as hypotheses, noting the actual process is unknown.
5. Recommended inspection or maintenance checks, clearly labelled as suggestions.
If the evidence does not support a conclusion, say so."""
    try:
        generated_text = _call_llm(prompt)
    except Exception as exc:
        logger.error("Uploaded anomaly explanation failed: %s", exc)
        return {"status": "error", "message": "LLM explanation request failed."}

    return {
        "status": "completed",
        "model": settings.LLM_MODEL,
        "row_id": row_id,
        "generated_text": generated_text,
        "evidence": context,
        "disclaimer": (
            "Possible causes and maintenance suggestions are hypotheses for engineering review."
        ),
    }


def _collect_evidence(db, aid, include_image, include_sensor, include_text, include_graph, include_rag):
    """Collect actual evidence from the database for the LLM prompt."""
    context = {}

    anomalies_q = db.query(Anomaly).filter(Anomaly.analysis_id == aid)
    if not include_image:
        anomalies_q = anomalies_q.filter(Anomaly.source_type != "image")
    if not include_sensor:
        anomalies_q = anomalies_q.filter(Anomaly.source_type != "sensor")
    if not include_text:
        anomalies_q = anomalies_q.filter(Anomaly.source_type != "text")

    anomalies = anomalies_q.limit(20).all()
    context["anomalies"] = [
        {"type": a.source_type, "prediction": a.prediction, "score": a.anomaly_score,
         "machine_id": a.machine_id, "model": a.model_name,
         "source_record_id": a.source_record_id, "source_file": a.source_file}
        for a in anomalies
    ]

    candidates = db.query(RootCauseCandidate).filter(
        RootCauseCandidate.analysis_id == aid
    ).order_by(RootCauseCandidate.rank).limit(10).all()
    context["root_causes"] = [
        {"id": str(c.id), "rank": c.rank, "score": c.score,
         "description": c.candidate_description, "supervision_type": c.supervision_type,
         "verification_status": c.verification_status}
        for c in candidates
    ]

    if include_graph:
        context["graph_paths"] = [c.evidence_paths for c in candidates[:3] if c.evidence_paths]

    if include_rag:
        from app.rag.rag_service import retrieve
        queries = [f"{a.prediction} {a.machine_id or ''}" for a in anomalies[:3]]
        context["rag_passages"] = []
        for q in queries:
            passages = retrieve(db, q, top_k=3)
            context["rag_passages"].extend(passages)

    return context


def _build_prompt(context):
    anomalies_str = json.dumps(context.get("anomalies", []), indent=2)
    root_causes_str = json.dumps(context.get("root_causes", []), indent=2)
    rag_str = json.dumps(context.get("rag_passages", [])[:5], indent=2)
    graph_str = json.dumps(context.get("graph_paths", []), indent=2)

    return f"""Based on the following analysis results, generate a structured explanation.

## Detected Anomalies
{anomalies_str}

## Ranked Possible Root Causes
{root_causes_str}

## Graph Evidence Paths
{graph_str}

## Retrieved Document Passages
{rag_str}

Generate a report with exactly these 11 sections:
1. Detected anomaly
2. Affected machine
3. Affected component
4. Visual evidence
5. Sensor evidence
6. Text evidence
7. Ranked possible causes
8. Explanation for each candidate
9. Supporting document references (cite only from retrieved passages above)
10. Recommended inspection
11. Missing evidence

Label each section clearly. Use [Model Prediction], [Evidence], [Interpretation], [Suggested Inspection] prefixes.
Do not invent findings or citations. State "No evidence available" where appropriate."""


def _call_llm(prompt):
    from openai import OpenAI

    client = OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)
    response = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Phase 11 extensions: chat, investigation, LLM status
# ---------------------------------------------------------------------------


def get_llm_status() -> dict:
    """Return LLM provider configuration status (no secrets exposed)."""
    configured = bool(settings.LLM_API_KEY)
    return {
        "configured": configured,
        "model": settings.LLM_MODEL if configured else None,
        "base_url": settings.LLM_BASE_URL if configured else None,
        "status": "ready" if configured else "not_configured",
        "message": (
            "LLM is configured and ready."
            if configured
            else "LLM not configured. Set LLM_API_KEY in backend/.env to enable."
        ),
    }


def chat(
    db: Session,
    question: str,
    conversation_id: Optional[str] = None,
    analysis_id: Optional[str] = None,
    machine_id: Optional[str] = None,
    top_k_retrieve: int = 5,
) -> dict:
    """Send a message to the LLM assistant with RAG context.

    Creates or continues a conversation. All answers are grounded in
    retrieved documents and actual project evidence. The LLM never
    invents findings or citations.

    Returns:
        dict with conversation_id, message_id, answer, citations, retrieved_sources
    """
    from app.db.models.rag import Conversation, ConversationMessage
    from app.rag.rag_service import retrieve

    if not question or not question.strip():
        return {"status": "error", "message": "question must not be empty"}

    # --- Get or create conversation ---
    conv = None
    if conversation_id:
        try:
            cid = validate_id(conversation_id, "conversation_id")
            conv = db.query(Conversation).filter(Conversation.id == cid).first()
        except Exception:
            pass

    if conv is None:
        conv = Conversation(
            title=question[:80],
            analysis_id=validate_id(analysis_id, "analysis_id") if analysis_id else None,
            machine_id=machine_id,
        )
        db.add(conv)
        db.flush()

    # --- Save user message ---
    user_msg = ConversationMessage(
        conversation_id=str(conv.id),
        role="user",
        content=question,
    )
    db.add(user_msg)
    db.flush()

    # --- Retrieve relevant passages ---
    retrieved = retrieve(db, question, top_k=top_k_retrieve)

    # --- Collect project evidence if analysis_id provided ---
    evidence_context = ""
    if analysis_id:
        try:
            aid = validate_id(analysis_id, "analysis_id")
            context = _collect_evidence(db, aid, True, True, True, True, False)
            if context.get("anomalies"):
                evidence_context = f"\n## Project Evidence\n{json.dumps(context['anomalies'][:5], indent=2)}"
        except Exception:
            pass

    # --- Build LLM status ---
    if not settings.LLM_API_KEY:
        answer = (
            "LLM is not configured. Set LLM_API_KEY in backend/.env to enable responses.\n\n"
            "Retrieved document passages are shown below for reference."
        )
        citations = _build_citations(retrieved)
        # Save assistant message
        assistant_msg = ConversationMessage(
            conversation_id=str(conv.id),
            role="assistant",
            content=answer,
            retrieved_chunks=retrieved,
            citations=citations,
        )
        db.add(assistant_msg)
        conv.n_messages = (conv.n_messages or 0) + 2
        from datetime import datetime as dt
        conv.last_message_at = dt.utcnow()
        db.commit()
        return {
            "status": "not_configured",
            "conversation_id": str(conv.id),
            "message_id": str(assistant_msg.id),
            "answer": answer,
            "citations": citations,
            "retrieved_sources": retrieved,
        }

    # --- Build grounded prompt ---
    history_msgs = _get_conversation_history(db, str(conv.id), limit=6)
    prompt = _build_chat_prompt(question, retrieved, evidence_context, history_msgs, machine_id)

    try:
        answer = _call_llm(prompt)
        token_usage = None
    except Exception as exc:
        logger.error(f"LLM chat call failed: {exc}")
        answer = f"LLM call failed: {exc}. Retrieved sources are shown below."
        token_usage = None

    citations = _build_citations(retrieved)

    # --- Save assistant message ---
    assistant_msg = ConversationMessage(
        conversation_id=str(conv.id),
        role="assistant",
        content=answer,
        retrieved_chunks=retrieved[:5],
        citations=citations,
        llm_model=settings.LLM_MODEL,
        token_usage=token_usage,
    )
    db.add(assistant_msg)
    conv.n_messages = (conv.n_messages or 0) + 2
    from datetime import datetime as dt
    conv.last_message_at = dt.utcnow()
    db.commit()

    return {
        "status": "completed",
        "conversation_id": str(conv.id),
        "message_id": str(assistant_msg.id),
        "answer": answer,
        "citations": citations,
        "retrieved_sources": retrieved,
    }


def investigate_root_cause(
    db: Session,
    candidate_id: str,
    top_k_retrieve: int = 5,
) -> dict:
    """Assemble evidence for a root-cause candidate and generate a grounded investigation summary.

    Retrieves:
    - Candidate metadata and evidence paths from the graph
    - Associated anomaly evidence (image, sensor, text)
    - XAI explanations
    - Relevant technical document passages

    Returns a structured investigation with supporting/contradictory evidence,
    suggested steps, and citations.
    """
    from datetime import datetime as dt

    from app.db.models.output import Explanation
    from app.db.models.rag import InvestigationRun
    from app.rag.rag_service import retrieve

    # Validate and load candidate
    try:
        cid = validate_id(candidate_id, "candidate_id")
    except Exception:
        return {"status": "error", "message": f"Invalid candidate_id: {candidate_id}"}

    candidate = db.query(RootCauseCandidate).filter(RootCauseCandidate.id == cid).first()
    if not candidate:
        return {"status": "error", "message": f"Candidate {candidate_id} not found"}

    # Create investigation run
    inv = InvestigationRun(
        candidate_id=cid,
        analysis_id=candidate.analysis_id,
        status="running",
    )
    db.add(inv)
    db.flush()
    inv_id = str(inv.id)

    # --- Collect evidence ---
    # Image + sensor anomalies for this analysis
    image_evidence = []
    sensor_evidence = []
    if candidate.analysis_id:
        anomalies = db.query(Anomaly).filter(Anomaly.analysis_id == candidate.analysis_id).limit(10).all()
        image_evidence = [
            {"record_id": a.source_record_id, "score": a.anomaly_score,
             "prediction": a.prediction, "model": a.model_name}
            for a in anomalies if a.source_type == "image"
        ]
        sensor_evidence = [
            {"record_id": a.source_record_id, "score": a.anomaly_score,
             "prediction": a.prediction, "model": a.model_name}
            for a in anomalies if a.source_type == "sensor"
        ]

    # XAI explanations for this analysis
    xai_evidence = []
    if candidate.analysis_id:
        exps = db.query(Explanation).filter(
            Explanation.analysis_id == candidate.analysis_id
        ).limit(5).all()
        xai_evidence = [
            {"method": (e.evidence_summary or {}).get("method"),
             "model": e.llm_model,
             "summary": (e.structured_sections or {}).get("note", "")[:200]}
            for e in exps
        ]

    # Graph evidence paths from the candidate
    graph_paths = candidate.evidence_paths or []

    # Build retrieval query from candidate description
    query = (candidate.candidate_description or "") + " " + (candidate.machine_id or "")
    if candidate.supporting_nodes:
        query += " " + " ".join(str(n) for n in candidate.supporting_nodes[:3])

    retrieved = retrieve(db, query.strip(), top_k=top_k_retrieve) if query.strip() else []

    # --- Assemble investigation ---
    inv.image_evidence = image_evidence
    inv.sensor_evidence = sensor_evidence
    inv.xai_evidence = xai_evidence
    inv.graph_paths = graph_paths
    inv.retrieved_passages = retrieved
    db.flush()

    if not settings.LLM_API_KEY:
        inv.investigation_summary = (
            "LLM not configured. Set LLM_API_KEY in backend/.env to generate investigation summary.\n"
            "Evidence assembled above is available for manual review."
        )
        inv.status = "completed"
        inv.supporting_evidence = image_evidence + sensor_evidence
        inv.contradictory_evidence = []
        inv.missing_evidence = ["LLM analysis unavailable — no API key configured"]
        inv.suggested_steps = []
        inv.citations = _build_citations(retrieved)
        inv.completed_at = dt.utcnow()
        db.commit()
        return _serialize_investigation(inv)

    # --- Generate LLM investigation summary ---
    inv_prompt = _build_investigation_prompt(
        candidate, image_evidence, sensor_evidence, xai_evidence,
        graph_paths, retrieved
    )
    try:
        summary = _call_llm(inv_prompt)
    except Exception as exc:
        logger.error(f"Investigation LLM call failed: {exc}")
        summary = f"LLM call failed: {exc}"
        inv.status = "failed"
        inv.error_message = str(exc)
        inv.completed_at = dt.utcnow()
        db.commit()
        return _serialize_investigation(inv)

    citations = _build_citations(retrieved)
    inv.investigation_summary = summary
    inv.supporting_evidence = image_evidence + sensor_evidence
    inv.contradictory_evidence = []
    inv.missing_evidence = []
    inv.suggested_steps = []
    inv.citations = citations
    inv.llm_model = settings.LLM_MODEL
    inv.status = "completed"
    inv.completed_at = dt.utcnow()
    db.commit()

    return _serialize_investigation(inv)


def list_conversations(db: Session, limit: int = 20) -> list[dict]:
    from app.db.models.rag import Conversation
    convs = db.query(Conversation).order_by(Conversation.created_at.desc()).limit(limit).all()
    return [
        {
            "id": str(c.id),
            "title": c.title,
            "n_messages": c.n_messages or 0,
            "last_message_at": c.last_message_at.isoformat() if c.last_message_at else None,
            "created_at": c.created_at.isoformat() if c.created_at else None,
        }
        for c in convs
    ]


def get_conversation(db: Session, conversation_id: str) -> Optional[dict]:
    from app.db.models.rag import Conversation, ConversationMessage
    cid = validate_id(conversation_id, "conversation_id")
    conv = db.query(Conversation).filter(Conversation.id == cid).first()
    if not conv:
        return None

    msgs = db.query(ConversationMessage).filter(
        ConversationMessage.conversation_id == cid
    ).order_by(ConversationMessage.created_at).all()

    return {
        "id": str(conv.id),
        "title": conv.title,
        "n_messages": conv.n_messages or 0,
        "analysis_id": str(conv.analysis_id) if conv.analysis_id else None,
        "machine_id": conv.machine_id,
        "created_at": conv.created_at.isoformat() if conv.created_at else None,
        "messages": [
            {
                "id": str(m.id),
                "role": m.role,
                "content": m.content,
                "citations": m.citations or [],
                "llm_model": m.llm_model,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in msgs
        ],
    }


def delete_conversation(db: Session, conversation_id: str) -> dict:
    from app.db.models.rag import Conversation
    cid = validate_id(conversation_id, "conversation_id")
    conv = db.query(Conversation).filter(Conversation.id == cid).first()
    if not conv:
        return {"error": f"Conversation {conversation_id} not found"}
    db.delete(conv)
    db.commit()
    return {"deleted": conversation_id}


def get_investigation(db: Session, investigation_id: str) -> Optional[dict]:
    from app.db.models.rag import InvestigationRun
    iid = validate_id(investigation_id, "investigation_id")
    inv = db.query(InvestigationRun).filter(InvestigationRun.id == iid).first()
    if not inv:
        return None
    return _serialize_investigation(inv)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_conversation_history(db, conv_id: str, limit: int = 6) -> list[dict]:
    from app.db.models.rag import ConversationMessage
    msgs = (
        db.query(ConversationMessage)
        .filter(ConversationMessage.conversation_id == conv_id)
        .order_by(ConversationMessage.created_at.desc())
        .limit(limit)
        .all()
    )
    return [{"role": m.role, "content": m.content[:800]} for m in reversed(msgs)]


def _build_chat_prompt(question: str, retrieved: list, evidence_context: str,
                       history: list, machine_id: Optional[str]) -> str:
    passages_str = ""
    for i, p in enumerate(retrieved[:5]):
        passages_str += (
            f"\n[Source {i+1}: {p.get('document_title', 'Unknown')} "
            f"p.{p.get('page', '?')} — {p.get('source_file', '')}]\n"
            f"{p.get('text', '')[:600]}\n"
        )

    history_str = ""
    for msg in history[-4:]:
        history_str += f"{msg['role'].upper()}: {msg['content'][:300]}\n"

    return f"""{SYSTEM_PROMPT}

## Conversation History
{history_str or "None"}

## Retrieved Technical Passages (cite only these)
{passages_str or "No documents ingested yet."}

{evidence_context}

## User Question
{question}

Answer concisely using only the retrieved passages and evidence above.
If the passages do not contain enough information, say so explicitly.
Do not invent document titles, page numbers, or technical facts.
Cite each fact with [Source N] from the passages above.
Label your own interpretations with [Interpretation].
"""


def _build_investigation_prompt(candidate, image_ev, sensor_ev, xai_ev,
                                 graph_paths, retrieved) -> str:
    passages_str = "\n".join(
        f"[{i+1}] {p.get('document_title')} p.{p.get('page','?')}: {p.get('text','')[:400]}"
        for i, p in enumerate(retrieved[:5])
    )
    return f"""{SYSTEM_PROMPT}

## Root-Cause Candidate (Hypothetical — NOT confirmed)
Description: {candidate.candidate_description}
Score: {candidate.score}
Machine: {candidate.machine_id}
Supervision: {candidate.supervision_type}
Verification: {candidate.verification_status}

IMPORTANT: This candidate is a model-generated HYPOTHESIS. Do NOT confirm it as a physical cause.

## Image Evidence
{json.dumps(image_ev, indent=2) or "None"}

## Sensor Evidence
{json.dumps(sensor_ev, indent=2) or "None"}

## XAI Evidence
{json.dumps(xai_ev, indent=2) or "None"}

## Graph Evidence Paths
{json.dumps(graph_paths, indent=2) or "None"}

## Retrieved Technical Document Passages (cite only these)
{passages_str or "No matching documents found."}

Generate a structured investigation report with these sections:
1. Candidate hypothesis (label as HYPOTHESIS, NOT confirmed cause)
2. Supporting evidence (from actual data above)
3. Contradictory or missing evidence
4. Relevant technical document passages (cite by [Source N])
5. Suggested investigation steps (from documented procedures only; label as SUGGESTED, requiring engineering approval)
6. Limitations and caveats

Do not invent findings, page numbers, or document references."""


def _build_citations(retrieved: list) -> list[dict]:
    return [
        {
            "document_title": r.get("document_title"),
            "page": r.get("page"),
            "section": r.get("section"),
            "source_file": r.get("source_file"),
            "relevance_score": r.get("relevance_score"),
            "text_preview": r.get("text", "")[:200],
        }
        for r in retrieved
        if r.get("document_title")
    ]


def _serialize_investigation(inv) -> dict:
    return {
        "id": str(inv.id),
        "candidate_id": str(inv.candidate_id) if inv.candidate_id else None,
        "analysis_id": str(inv.analysis_id) if inv.analysis_id else None,
        "status": inv.status,
        "investigation_summary": inv.investigation_summary,
        "supporting_evidence": inv.supporting_evidence or [],
        "contradictory_evidence": inv.contradictory_evidence or [],
        "missing_evidence": inv.missing_evidence or [],
        "suggested_steps": inv.suggested_steps or [],
        "citations": inv.citations or [],
        "retrieved_passages": (inv.retrieved_passages or [])[:5],
        "llm_model": inv.llm_model,
        "error_message": inv.error_message,
        "created_at": inv.created_at.isoformat() if inv.created_at else None,
        "completed_at": inv.completed_at.isoformat() if inv.completed_at else None,
        "disclaimer": (
            "This investigation summary is LLM-generated from retrieved evidence. "
            "It is NOT a confirmed physical diagnosis. All findings require engineering verification."
        ),
    }
