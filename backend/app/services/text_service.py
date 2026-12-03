"""Industrial text analysis service.

Implements: text loading, preprocessing, embeddings, NER, classification, semantic search.
All DB queries use string-form IDs (GUID type stores VARCHAR(36)).
"""

import os
import logging
import numpy as np
from typing import Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.id_helpers import validate_id
from app.db.models.dataset import Dataset, DatasetFile, DatasetMapping
from app.db.models.records import TextRecord, TextEntity
from app.db.models.ml import ModelRun

logger = logging.getLogger("industrial_ai.text_service")


def run_text_analysis(
    db: Session,
    dataset_id: str,
    model_name: str = "all-MiniLM-L6-v2",
    params: Optional[dict] = None,
) -> dict:
    """Run text analysis: load text, embed, extract entities, optional classify."""
    params = params or {}
    ds_id = validate_id(dataset_id, "dataset_id")

    model_run = ModelRun(
        model_name=model_name,
        model_type="text",
        task="analysis",
        dataset_ids=[ds_id],
        config=params,
        status="running",
        progress=0.0,
    )
    db.add(model_run)
    db.flush()
    run_id = str(model_run.id)

    try:
        dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
        if not dataset:
            raise ValueError(f"Dataset {ds_id} not found")

        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
        role_map = {m.role: m.column_name for m in mappings}
        text_roles = ["maintenance_description", "fault_description", "maintenance_action"]
        text_cols = [m.column_name for m in mappings if m.role in text_roles]
        machine_col = role_map.get("machine_id")
        label_col = role_map.get("anomaly_label") or role_map.get("root_cause_label")

        # Load texts
        texts, src_ids, machine_ids, labels_list = [], [], [], []
        max_records = max(1, int(params.get("max_records", 500)))

        for f in files:
            ext = f.filepath.rsplit(".", 1)[-1].lower() if "." in f.filepath else ""
            if ext == "txt":
                with open(f.filepath, "r", encoding="utf-8", errors="replace") as fh:
                    for idx, line in enumerate(fh):
                        if len(texts) >= max_records:
                            break
                        line = line.strip()
                        if line:
                            texts.append(line); src_ids.append(str(idx)); machine_ids.append(None); labels_list.append(None)
            elif ext in ("csv", "xlsx", "json"):
                import pandas as pd
                df = pd.read_csv(f.filepath) if ext == "csv" else (pd.read_excel(f.filepath) if ext == "xlsx" else pd.read_json(f.filepath))
                cols = text_cols if text_cols else _find_text_cols(df)
                for idx, row in df.iterrows():
                    if len(texts) >= max_records:
                        break
                    combined = " ".join(str(row[c]) for c in cols if c in df.columns and pd.notna(row[c]))
                    if combined.strip():
                        texts.append(combined.strip())
                        src_ids.append(str(idx))
                        machine_ids.append(str(row[machine_col]) if machine_col and machine_col in df.columns and pd.notna(row[machine_col]) else None)
                        labels_list.append(str(row[label_col]) if label_col and label_col in df.columns else None)
            elif ext == "docx":
                try:
                    from docx import Document as DocxDoc
                    doc = DocxDoc(f.filepath)
                    for idx, para in enumerate(doc.paragraphs):
                        if para.text.strip():
                            texts.append(para.text.strip()); src_ids.append(str(idx)); machine_ids.append(None); labels_list.append(None)
                except ImportError:
                    logger.warning("python-docx not installed")
            elif ext == "pdf":
                try:
                    import pdfplumber
                    with pdfplumber.open(f.filepath) as pdf:
                        for idx, page in enumerate(pdf.pages):
                            page_text = page.extract_text() or ""
                            for line in page_text.split("\n"):
                                if line.strip():
                                    texts.append(line.strip()); src_ids.append(f"p{idx}"); machine_ids.append(None); labels_list.append(None)
                except ImportError:
                    logger.warning("pdfplumber not installed")

        if not texts:
            model_run.status = "failed"
            model_run.error_message = "No text records found"
            db.commit()
            return {"analysis_id": run_id, "status": "failed", "error": "No text records found"}

        logger.info(f"Text analysis: {len(texts)} records")
        model_run.n_records_total = len(texts)
        db.commit()

        # Embed
        from app.ml.text.embedding import TextEmbeddingModel
        emb_model = TextEmbeddingModel(model_name)
        embeddings = emb_model.encode(texts)  # (n, 384)

        # NER
        from app.ml.text.ner import extract_entities_batch
        all_entities = extract_entities_batch(texts)

        # Optional classification
        train_metrics = {}
        unique_labels = list({l for l in labels_list if l is not None})
        if len(unique_labels) >= 2:
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import cross_val_score
                X_clf = embeddings
                y_clf = np.array(labels_list)
                valid = y_clf != None  # noqa: E711
                if valid.sum() >= 4:
                    clf = LogisticRegression(max_iter=500, random_state=42)
                    cv = min(3, valid.sum())
                    scores = cross_val_score(clf, X_clf[valid], y_clf[valid], cv=cv, scoring="f1_weighted")
                    train_metrics["cv_f1"] = float(scores.mean())
            except Exception as e:
                logger.debug(f"Classification skipped: {e}")

        # Store records with entities, relations, and classification
        n_entities = 0
        n_relations = 0
        n_classified = 0

        # Lazy import for relation extraction and classification
        from app.ml.text.ner import extract_relations_batch, classify_text_batch

        all_relations = extract_relations_batch(texts, all_entities)
        all_classifications = classify_text_batch(texts)

        from app.db.models.records import TextRelationship, TextAnnotation

        for i, text in enumerate(texts):
            tr = TextRecord(
                dataset_id=ds_id,
                source_record_id=src_ids[i],
                text_content=text,
                text_length=len(text),
                label=labels_list[i],
                machine_id=machine_ids[i],
                source_file=(files[0].original_filename if files else None),
            )
            db.add(tr)
            db.flush()

            # Store entities with provenance
            entity_db_ids = []
            for ent in all_entities[i]:
                source_evidence = text[max(0, ent.get("span_start", 0)-20):min(len(text), ent.get("span_end", 0)+20)]
                db_entity = TextEntity(
                    text_record_id=tr.id,
                    entity_type=ent["type"],
                    entity_text=ent["text"],
                    span_start=ent.get("span_start"),
                    span_end=ent.get("span_end"),
                    confidence=ent.get("confidence"),
                    review_status="unreviewed",
                    extraction_method=ent.get("method", "regex"),
                    source_evidence=source_evidence,
                )
                db.add(db_entity)
                db.flush()
                entity_db_ids.append(str(db_entity.id))
                n_entities += 1

            # Store relations
            for rel in all_relations[i]:
                src_idx = rel["source_idx"]
                tgt_idx = rel["target_idx"]
                if src_idx < len(entity_db_ids) and tgt_idx < len(entity_db_ids):
                    db.add(TextRelationship(
                        text_record_id=tr.id,
                        source_entity_id=entity_db_ids[src_idx],
                        target_entity_id=entity_db_ids[tgt_idx],
                        relation_type=rel["relation_type"],
                        evidence=rel.get("evidence"),
                        confidence=rel.get("confidence"),
                        review_status="unreviewed",
                        extraction_method=rel.get("method", "rule_based"),
                    ))
                    n_relations += 1

            # Store classification in label if no label was provided
            classification = all_classifications[i]
            if classification["category"] != "unknown" and not labels_list[i]:
                tr.label = classification["category"]
                n_classified += 1

        model_run.status = "completed"
        model_run.progress = 1.0
        model_run.n_records_processed = len(texts)
        model_run.metrics = {
            "n_entities": n_entities,
            "n_relations": n_relations,
            "n_classified": n_classified,
            "embedding_dim": int(embeddings.shape[1]),
            **train_metrics,
        }
        db.commit()

        return {
            "analysis_id": run_id,
            "n_records": len(texts),
            "n_entities": n_entities,
            "n_relations": n_relations,
            "n_classified": n_classified,
            "embedding_dim": int(embeddings.shape[1]),
            "status": "completed",
        }

    except Exception as exc:
        logger.error(f"Text analysis failed: {exc}", exc_info=True)
        model_run.status = "failed"
        model_run.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"analysis_id": run_id, "status": "failed", "error": str(exc)}


def _find_text_cols(df) -> list:
    """Find likely text columns heuristically."""
    import pandas as pd
    cols = []
    for c in df.columns:
        if df[c].dtype == object:
            avg = df[c].dropna().astype(str).str.len().mean()
            if avg > 20:
                cols.append(c)
    return cols[:3]  # limit to 3


def semantic_search(
    db: Session,
    query: str,
    top_k: int = 5,
    dataset_id: Optional[str] = None,
) -> list[dict]:
    """Semantic search across text records using cosine similarity."""
    from app.ml.text.embedding import TextEmbeddingModel

    q = db.query(TextRecord)
    if dataset_id:
        ds_id = validate_id(dataset_id, "dataset_id")
        q = q.filter(TextRecord.dataset_id == ds_id)

    records = q.all()
    if not records:
        return []

    texts = [r.text_content for r in records]
    emb_model = TextEmbeddingModel()
    q_emb = emb_model.encode_single(query)
    rec_embs = emb_model.encode(texts)

    # Cosine similarity
    norms_rec = np.linalg.norm(rec_embs, axis=1, keepdims=True)
    norms_q = float(np.linalg.norm(q_emb))
    if norms_q < 1e-9:
        return []
    sims = (rec_embs @ q_emb) / (norms_rec.squeeze() * norms_q + 1e-9)

    top_idx = np.argsort(sims)[-top_k:][::-1]
    return [
        {
            "record_id": str(records[i].id),
            "source_record_id": records[i].source_record_id,
            "text": records[i].text_content[:500],
            "score": round(float(sims[i]), 4),
            "machine_id": records[i].machine_id,
        }
        for i in top_idx
        if sims[i] >= 0.1
    ]


# ---------------------------------------------------------------------------
# Phase 6: Entity management, experiments, review, and annotation
# ---------------------------------------------------------------------------

TEXT_NLP_METHODS = {
    "regex_ner": {
        "label": "Rule-based NER (Domain Regex Patterns)",
        "requires_model": False,
        "description": "Extracts entities using industrial domain regex patterns. Always available. 7 entity types: machine, component, fault, symptom, failure_mode, maintenance_action, possible_cause.",
    },
    "transformer_ner": {
        "label": "Transformer NER (dslim/bert-base-NER)",
        "requires_model": True,
        "description": "Uses a pretrained BERT NER model for general entity extraction. Lazy-loaded. Requires transformers package.",
    },
    "sentence_embeddings": {
        "label": "Sentence Embeddings (all-MiniLM-L6-v2)",
        "requires_model": True,
        "description": "Generates 384-dim embeddings for semantic search and similarity. Requires sentence-transformers package.",
    },
    "rule_classification": {
        "label": "Rule-based Text Classification",
        "requires_model": False,
        "description": "Classifies text into 6 categories: maintenance_report, fault_report, inspection_report, repair_record, incident_report, troubleshooting_note.",
    },
    "relation_extraction": {
        "label": "Rule-based Relation Extraction",
        "requires_model": False,
        "description": "Extracts relationships between entities based on co-occurrence and proximity. 10 relation types.",
    },
}


def get_text_nlp_methods() -> list[dict]:
    """Return available NLP methods with their capabilities."""
    return [{"name": k, **v} for k, v in TEXT_NLP_METHODS.items()]


def get_text_compatible_datasets(db: Session) -> list[dict]:
    """List datasets that contain text files or text columns."""
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    result = []
    for d in datasets:
        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == str(d.id)).all()
        has_text_files = d.type == "text" or any(
            f.filename.rsplit(".", 1)[-1].lower() in ("txt", "docx", "pdf", "csv", "xlsx", "json")
            for f in files if f.filename
        )
        has_text_cols = any(
            m.role in ("maintenance_description", "fault_description", "maintenance_action")
            for m in db.query(DatasetMapping).filter(DatasetMapping.dataset_id == str(d.id)).all()
        )
        if has_text_files or has_text_cols:
            # Count text records
            n_text_records = db.query(TextRecord).filter(TextRecord.dataset_id == str(d.id)).count()
            n_entities = db.query(TextEntity).join(TextRecord).filter(
                TextRecord.dataset_id == str(d.id)
            ).count()
            result.append({
                "id": str(d.id),
                "name": d.name,
                "type": d.type,
                "status": d.status,
                "n_files": d.n_files,
                "n_records": d.n_records,
                "n_text_records": n_text_records,
                "n_entities": n_entities,
                "has_text_files": has_text_files,
                "has_text_columns": has_text_cols,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            })
    return result


def get_text_experiments(db: Session) -> list[dict]:
    """List all text model runs."""
    runs = db.query(ModelRun).filter(ModelRun.model_type == "text").order_by(ModelRun.created_at.desc()).all()
    return [
        {
            "id": str(r.id), "model_name": r.model_name, "task": r.task,
            "status": r.status, "progress": r.progress,
            "n_records_processed": r.n_records_processed, "n_records_total": r.n_records_total,
            "metrics": r.metrics, "error_message": r.error_message,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]


def get_text_experiment_detail(db: Session, experiment_id: str) -> dict:
    """Get a single text experiment with full details."""
    exp_id = validate_id(experiment_id, "experiment_id")
    exp = db.query(ModelRun).filter(ModelRun.id == exp_id).first()
    if not exp:
        return {"error": "Experiment not found"}
    return {
        "id": str(exp.id), "model_name": exp.model_name, "task": exp.task,
        "status": exp.status, "config": exp.config, "metrics": exp.metrics,
        "n_records_processed": exp.n_records_processed,
        "n_records_total": exp.n_records_total,
        "error_message": exp.error_message,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
    }


def get_entities(
    db: Session,
    dataset_id: str = None,
    entity_type: str = None,
    review_status: str = None,
    page: int = 1,
    page_size: int = 50,
) -> dict:
    """List extracted entities with filtering."""
    from app.db.models.records import TextEntity
    q = db.query(TextEntity).join(TextRecord)
    if dataset_id:
        ds_id = validate_id(dataset_id, "dataset_id")
        q = q.filter(TextRecord.dataset_id == ds_id)
    if entity_type:
        q = q.filter(TextEntity.entity_type == entity_type)
    if review_status:
        q = q.filter(TextEntity.review_status == review_status)

    total = q.count()
    entities = q.order_by(TextEntity.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "results": [
            {
                "id": str(e.id),
                "text_record_id": str(e.text_record_id),
                "entity_type": e.entity_type,
                "entity_text": e.entity_text,
                "span_start": e.span_start,
                "span_end": e.span_end,
                "confidence": e.confidence,
                "review_status": e.review_status,
                "extraction_method": e.extraction_method,
                "source_evidence": e.source_evidence,
                "created_at": e.created_at.isoformat() if e.created_at else None,
                "updated_at": e.updated_at.isoformat() if e.updated_at else None,
            }
            for e in entities
        ],
    }


def get_entity_detail(db: Session, entity_id: str) -> dict:
    """Get a single entity with full detail including source text record."""
    from app.db.models.records import TextEntity
    ent_id = validate_id(entity_id, "entity_id")
    entity = db.query(TextEntity).filter(TextEntity.id == ent_id).first()
    if not entity:
        return {"error": "Entity not found"}

    text_record = db.query(TextRecord).filter(TextRecord.id == entity.text_record_id).first()

    # Get relationships involving this entity
    from app.db.models.records import TextRelationship
    relations = db.query(TextRelationship).filter(
        (TextRelationship.source_entity_id == ent_id) | (TextRelationship.target_entity_id == ent_id)
    ).all()

    # Get annotations
    from app.db.models.records import TextAnnotation
    annotations = db.query(TextAnnotation).filter(TextAnnotation.entity_id == ent_id).all()

    return {
        "id": str(entity.id),
        "text_record_id": str(entity.text_record_id),
        "entity_type": entity.entity_type,
        "entity_text": entity.entity_text,
        "span_start": entity.span_start,
        "span_end": entity.span_end,
        "confidence": entity.confidence,
        "review_status": entity.review_status,
        "extraction_method": entity.extraction_method,
        "source_evidence": entity.source_evidence,
        "created_at": entity.created_at.isoformat() if entity.created_at else None,
        "updated_at": entity.updated_at.isoformat() if entity.updated_at else None,
        "text_record": {
            "id": str(text_record.id) if text_record else None,
            "text_content": text_record.text_content[:1000] if text_record else None,
            "source_record_id": text_record.source_record_id if text_record else None,
            "machine_id": text_record.machine_id if text_record else None,
            "source_file": text_record.source_file if text_record else None,
        } if text_record else None,
        "relationships": [
            {
                "id": str(r.id),
                "relation_type": r.relation_type,
                "source_entity_id": str(r.source_entity_id),
                "target_entity_id": str(r.target_entity_id),
                "evidence": r.evidence,
                "review_status": r.review_status,
            }
            for r in relations
        ],
        "annotations": [
            {
                "id": str(a.id),
                "action": a.action,
                "original_entity_type": a.original_entity_type,
                "corrected_entity_type": a.corrected_entity_type,
                "user_note": a.user_note,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in annotations
        ],
    }


def update_entity_review(
    db: Session,
    entity_id: str,
    action: str,
    corrected_type: str = None,
    corrected_text: str = None,
    user_note: str = None,
) -> dict:
    """Update entity review status and optionally correct its type/text.

    Actions: confirm, correct, reject, add
    """
    from app.db.models.records import TextEntity, TextAnnotation

    ent_id = validate_id(entity_id, "entity_id")
    entity = db.query(TextEntity).filter(TextEntity.id == ent_id).first()
    if not entity:
        return {"error": "Entity not found"}

    original_type = entity.entity_type
    original_text = entity.entity_text

    # Record annotation
    annotation = TextAnnotation(
        entity_id=ent_id,
        action=action,
        original_entity_type=original_type,
        original_entity_text=original_text,
        corrected_entity_type=corrected_type,
        corrected_entity_text=corrected_text,
        user_note=user_note,
    )
    db.add(annotation)

    # Update entity based on action
    if action == "confirm":
        entity.review_status = "user_confirmed"
    elif action == "correct":
        entity.review_status = "user_corrected"
        if corrected_type:
            entity.entity_type = corrected_type
        if corrected_text:
            entity.entity_text = corrected_text
    elif action == "reject":
        entity.review_status = "rejected"
    elif action == "add":
        # Adding a new entity is handled separately, but can be used to confirm a user-added entity
        entity.review_status = "user_confirmed"
        entity.extraction_method = "user_added"

    db.commit()

    return {
        "entity_id": entity_id,
        "action": action,
        "review_status": entity.review_status,
        "message": f"Entity {action}ed successfully.",
    }


def get_entity_summary(db: Session, dataset_id: str = None) -> dict:
    """Get summary counts of entities by type and review status."""
    from app.db.models.records import TextEntity
    q = db.query(TextEntity).join(TextRecord)
    if dataset_id:
        ds_id = validate_id(dataset_id, "dataset_id")
        q = q.filter(TextRecord.dataset_id == ds_id)

    entities = q.all()

    by_type = {}
    by_review = {}
    by_method = {}
    for e in entities:
        by_type[e.entity_type] = by_type.get(e.entity_type, 0) + 1
        by_review[e.review_status] = by_review.get(e.review_status, 0) + 1
        by_method[e.extraction_method] = by_method.get(e.extraction_method, 0) + 1

    # Count relations
    from app.db.models.records import TextRelationship
    rel_q = db.query(TextRelationship).join(TextRecord)
    if dataset_id:
        ds_id = validate_id(dataset_id, "dataset_id")
        rel_q = rel_q.filter(TextRecord.dataset_id == ds_id)
    n_relations = rel_q.count()

    # Count classifications (text records with labels)
    text_q = db.query(TextRecord)
    if dataset_id:
        text_q = text_q.filter(TextRecord.dataset_id == ds_id)
    n_classified = text_q.filter(TextRecord.label.isnot(None)).count()

    return {
        "total_entities": len(entities),
        "by_type": by_type,
        "by_review_status": by_review,
        "by_extraction_method": by_method,
        "total_relations": n_relations,
        "total_classified": n_classified,
    }
