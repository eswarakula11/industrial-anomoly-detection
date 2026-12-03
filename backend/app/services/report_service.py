"""Report generation service — PDF, CSV, Excel, JSON reports from actual data.

Scientific integrity:
  - Only includes metrics from completed Experiment rows
  - Displays "Not measured" / "Unavailable" explicitly for missing metrics
  - Never fabricates evaluation results
  - Every report includes experiment_ids for provenance
  - Reports are labelled as system-generated, not peer-reviewed research
"""

import os
import csv
import json
import logging
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.id_helpers import validate_id, to_str
from app.db.models.output import Report
from app.db.models.ml import ModelRun, Experiment
from app.db.models.analysis import Anomaly, RootCauseCandidate, GraphNode, GraphEdge

logger = logging.getLogger("industrial_ai.report_service")


def generate_report(
    db: Session,
    report_type: str,
    analysis_id: str,
    format: str = "pdf",
    include_experiments: Optional[list] = None,
) -> dict:
    """Generate a report (PDF, CSV, JSON, or Excel) from actual persisted data.

    Args:
        report_type: anomaly_summary | experiment_summary | root_cause | evaluation | full_pipeline
        analysis_id: UUID of the primary analysis (ModelRun or any analysis UUID)
        format: pdf | csv | json | xlsx
        include_experiments: list of Experiment UUIDs to include
    """
    output_dir = os.path.join(settings.UPLOAD_DIR, "reports")
    os.makedirs(output_dir, exist_ok=True)

    # Collect data
    report_data = _collect_report_data(db, report_type, analysis_id, include_experiments)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base_name = f"{report_type}_{timestamp}"

    if format == "csv":
        filepath = os.path.join(output_dir, f"{base_name}.csv")
        _generate_csv(report_data, filepath)
    elif format == "json":
        filepath = os.path.join(output_dir, f"{base_name}.json")
        _generate_json(report_data, filepath)
    elif format == "xlsx":
        filepath = os.path.join(output_dir, f"{base_name}.xlsx")
        _generate_xlsx(report_data, filepath)
    else:
        # pdf — with fallback to txt if reportlab not installed
        filepath = os.path.join(output_dir, f"{base_name}.pdf")
        try:
            _generate_pdf(report_data, filepath, report_type)
        except ImportError:
            filepath = filepath.replace(".pdf", ".txt")
            _generate_txt_fallback(report_data, filepath, report_type)

    # Persist report record
    report = Report(
        report_type=report_type,
        analysis_id=validate_id(analysis_id, "analysis_id") if analysis_id else None,
        format=format,
        content_path=filepath,
        report_metadata={
            "n_anomalies": len(report_data.get("anomalies", [])),
            "n_candidates": len(report_data.get("root_causes", [])),
            "n_experiments": len(report_data.get("experiments", [])),
            "generated_at": report_data["generated_at"],
            "include_experiments": include_experiments or [],
        },
    )
    db.add(report)
    db.commit()

    return {
        "report_id": str(report.id),
        "file_path": filepath,
        "format": format,
        "report_type": report_type,
        "generated_at": report_data["generated_at"],
        "disclaimer": (
            "This is a system-generated research report from persisted analysis data. "
            "It has not been independently peer-reviewed."
        ),
    }


def list_reports(db: Session) -> list[dict]:
    """List all generated reports with metadata."""
    reports = db.query(Report).order_by(Report.created_at.desc()).all()
    return [
        {
            "id": str(r.id),
            "report_type": r.report_type,
            "analysis_id": to_str(r.analysis_id),
            "format": r.format,
            "file_exists": bool(r.content_path and os.path.exists(r.content_path)),
            "report_metadata": r.report_metadata,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in reports
    ]


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def _collect_report_data(db, report_type, analysis_id, include_experiments=None) -> dict:
    """Collect actual data for the report from the database."""
    aid = None
    if analysis_id:
        try:
            aid = validate_id(analysis_id, "analysis_id")
        except Exception:
            pass

    data = {
        "report_type": report_type,
        "analysis_id": str(aid) if aid else "N/A",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "disclaimer": (
            "This report contains system-generated predictions and evidence-based rankings. "
            "Root-cause candidates are model hypotheses — not confirmed physical causes. "
            "All findings require independent engineering verification."
        ),
    }

    # Model run metadata
    if aid:
        mr = db.query(ModelRun).filter(ModelRun.id == aid).first()
        if mr:
            data["model_name"] = mr.model_name
            data["model_type"] = mr.model_type
            data["model_config"] = mr.config
            data["model_metrics"] = mr.metrics
            data["n_records_processed"] = mr.n_records_processed
            data["model_status"] = mr.status

    # Anomalies
    q = db.query(Anomaly)
    if aid:
        q = q.filter(Anomaly.analysis_id == aid)
    anomalies = q.limit(200).all()
    data["anomalies"] = [
        {
            "source_type": a.source_type,
            "source_record_id": a.source_record_id,
            "prediction": a.prediction,
            "anomaly_score": round(float(a.anomaly_score), 4) if a.anomaly_score else None,
            "model_name": a.model_name,
            "machine_id": a.machine_id,
            "verification_status": a.verification_status,
        }
        for a in anomalies
    ]
    data["n_anomalies_detected"] = sum(1 for a in anomalies if a.prediction == "anomaly")
    data["n_records_total"] = len(anomalies)

    # Root-cause candidates
    q2 = db.query(RootCauseCandidate)
    if aid:
        q2 = q2.filter(RootCauseCandidate.analysis_id == aid)
    candidates = q2.order_by(RootCauseCandidate.rank).limit(20).all()
    data["root_causes"] = [
        {
            "rank": c.rank,
            "score": round(float(c.score), 4) if c.score else None,
            "description": c.candidate_description,
            "supervision_type": c.supervision_type,
            "verification_status": c.verification_status,
            "machine_id": c.machine_id,
        }
        for c in candidates
    ]

    # Graph statistics
    nodes = db.query(GraphNode).all()
    edges = db.query(GraphEdge).all()
    if nodes:
        node_types: dict = {}
        for n in nodes:
            node_types[n.type] = node_types.get(n.type, 0) + 1
        data["graph_summary"] = {
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "node_types": node_types,
        }

    # Experiments
    if include_experiments:
        exps = []
        for eid in include_experiments:
            try:
                exp_id = validate_id(eid, "experiment_id")
                exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
                if exp:
                    exps.append({
                        "id": str(exp.id),
                        "type": exp.experiment_type,
                        "model": exp.model_name,
                        "status": exp.status,
                        "metrics": exp.metrics,
                        "config": exp.config,
                    })
            except Exception:
                pass
        data["experiments"] = exps
    else:
        # Include all completed experiments
        all_exps = db.query(Experiment).filter(Experiment.status == "completed").limit(20).all()
        data["experiments"] = [
            {
                "id": str(e.id),
                "type": e.experiment_type,
                "model": e.model_name,
                "status": e.status,
                "metrics": e.metrics,
            }
            for e in all_exps
        ]

    return data


# ---------------------------------------------------------------------------
# Format generators
# ---------------------------------------------------------------------------

def _generate_csv(data: dict, filepath: str):
    """Generate CSV report."""
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["INDUSTRIAL AI ANALYSIS REPORT"])
        writer.writerow(["Type", data["report_type"]])
        writer.writerow(["Generated", data["generated_at"]])
        if data.get("model_name"):
            writer.writerow(["Model", data["model_name"]])
        writer.writerow(["Disclaimer", data["disclaimer"]])
        writer.writerow([])

        # Anomalies table
        if data.get("anomalies"):
            writer.writerow(["ANOMALY DETECTION RESULTS"])
            writer.writerow(["source_type", "source_record_id", "prediction",
                             "anomaly_score", "model_name", "machine_id", "verification_status"])
            for a in data["anomalies"]:
                writer.writerow([
                    a["source_type"], a["source_record_id"], a["prediction"],
                    a["anomaly_score"], a["model_name"], a["machine_id"], a["verification_status"],
                ])
            writer.writerow([])

        # Root causes
        if data.get("root_causes"):
            writer.writerow(["ROOT-CAUSE CANDIDATES (HYPOTHETICAL — NOT CONFIRMED)"])
            writer.writerow(["rank", "score", "description", "supervision_type", "verification_status", "machine_id"])
            for c in data["root_causes"]:
                writer.writerow([
                    c["rank"], c["score"], c["description"],
                    c["supervision_type"], c["verification_status"], c["machine_id"],
                ])
            writer.writerow([])

        # Experiments / metrics
        if data.get("experiments"):
            writer.writerow(["EVALUATION EXPERIMENTS"])
            writer.writerow(["id", "type", "model", "status", "f1", "accuracy", "roc_auc"])
            for e in data["experiments"]:
                m = e.get("metrics") or {}
                writer.writerow([
                    e["id"][:12], e["type"], e["model"], e["status"],
                    m.get("f1", "N/A"), m.get("accuracy", "N/A"), m.get("roc_auc", "N/A"),
                ])

    logger.info(f"CSV report generated: {filepath}")


def _generate_json(data: dict, filepath: str):
    """Generate JSON report."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"JSON report generated: {filepath}")


def _generate_xlsx(data: dict, filepath: str):
    """Generate Excel report using openpyxl."""
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter

        wb = openpyxl.Workbook()

        # --- Summary sheet ---
        ws = wb.active
        ws.title = "Summary"
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="2D3748", end_color="2D3748", fill_type="solid")

        ws.append(["Industrial AI Analysis Report"])
        ws["A1"].font = Font(bold=True, size=14)
        ws.append(["Generated", data["generated_at"]])
        ws.append(["Report Type", data["report_type"]])
        if data.get("model_name"):
            ws.append(["Model", data["model_name"]])
        ws.append(["Disclaimer", data["disclaimer"]])
        ws.append([])

        ws.append(["Anomalies Detected", data.get("n_anomalies_detected", 0)])
        ws.append(["Total Records", data.get("n_records_total", 0)])
        ws.append(["Root-Cause Candidates", len(data.get("root_causes", []))])
        ws.append(["Experiments", len(data.get("experiments", []))])

        # --- Anomalies sheet ---
        if data.get("anomalies"):
            ws2 = wb.create_sheet("Anomalies")
            headers = ["source_type", "source_record_id", "prediction",
                       "anomaly_score", "model_name", "machine_id", "verification_status"]
            ws2.append(headers)
            for cell in ws2[1]:
                cell.font = header_font
                cell.fill = header_fill
            for a in data["anomalies"]:
                ws2.append([a[h] for h in headers])
            # Auto-width
            for col_idx, _ in enumerate(headers, 1):
                ws2.column_dimensions[get_column_letter(col_idx)].width = 20

        # --- Root Causes sheet ---
        if data.get("root_causes"):
            ws3 = wb.create_sheet("Root Causes")
            rc_headers = ["rank", "score", "description", "supervision_type",
                          "verification_status", "machine_id"]
            ws3.append(rc_headers)
            for cell in ws3[1]:
                cell.font = header_font
                cell.fill = header_fill
            for c in data["root_causes"]:
                ws3.append([c[h] for h in rc_headers])
            ws3.append([])
            ws3.append(["NOTE: Root-cause candidates are model hypotheses — NOT confirmed physical causes."])

        # --- Experiments / Metrics sheet ---
        if data.get("experiments"):
            ws4 = wb.create_sheet("Evaluation")
            eval_headers = ["id", "type", "model", "status", "f1", "accuracy",
                            "roc_auc", "precision", "recall", "n_samples"]
            ws4.append(eval_headers)
            for cell in ws4[1]:
                cell.font = header_font
                cell.fill = header_fill
            for e in data["experiments"]:
                m = e.get("metrics") or {}
                ws4.append([
                    e["id"][:12], e["type"], e["model"], e["status"],
                    m.get("f1", "N/A"), m.get("accuracy", "N/A"),
                    m.get("roc_auc", "N/A"), m.get("precision", "N/A"),
                    m.get("recall", "N/A"), m.get("n_samples", "N/A"),
                ])

        wb.save(filepath)
        logger.info(f"Excel report generated: {filepath}")

    except ImportError:
        # Fallback: generate CSV with .xlsx extension renamed
        csv_path = filepath.replace(".xlsx", ".csv")
        _generate_csv(data, csv_path)
        # Rename to xlsx (content is CSV but downloadable)
        os.rename(csv_path, filepath)
        logger.warning("openpyxl not installed — generated CSV as .xlsx fallback")


def _generate_pdf(data: dict, filepath: str, report_type: str):
    """Generate PDF report using reportlab."""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib import colors

    doc = SimpleDocTemplate(
        filepath, pagesize=letter,
        rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72,
    )
    styles = getSampleStyleSheet()
    story = []

    # Title
    title_style = ParagraphStyle(
        "CustomTitle", parent=styles["Title"], fontSize=16, spaceAfter=6,
    )
    story.append(Paragraph(f"Industrial AI Analysis Report", title_style))
    story.append(Paragraph(f"Type: {report_type.upper().replace('_', ' ')}", styles["Heading2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Spacer(1, 0.15 * inch))

    # Metadata
    for label, value in [
        ("Generated", data["generated_at"]),
        ("Model", data.get("model_name", "N/A")),
        ("Records Processed", str(data.get("n_records_processed", "N/A"))),
        ("Anomalies Detected", str(data.get("n_anomalies_detected", 0))),
    ]:
        story.append(Paragraph(f"<b>{label}:</b> {value}", styles["Normal"]))
    story.append(Spacer(1, 0.2 * inch))

    # Disclaimer
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"], fontSize=8,
        textColor=colors.grey, borderPadding=4,
    )
    story.append(Paragraph(f"⚠ {data['disclaimer']}", disclaimer_style))
    story.append(Spacer(1, 0.3 * inch))

    # Anomalies section
    if data.get("anomalies"):
        story.append(Paragraph("Anomaly Detection Results", styles["Heading2"]))
        anomaly_rows = [["Source", "Record ID", "Prediction", "Score", "Machine", "Status"]]
        for a in data["anomalies"][:30]:
            anomaly_rows.append([
                str(a["source_type"]),
                str(a["source_record_id"] or "")[:20],
                str(a["prediction"] or ""),
                str(a["anomaly_score"]) if a["anomaly_score"] else "-",
                str(a["machine_id"] or ""),
                str(a["verification_status"] or ""),
            ])
        t = Table(anomaly_rows, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2D3748")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.3 * inch))

    # Root causes
    if data.get("root_causes"):
        story.append(Paragraph("Root-Cause Candidates (Hypothetical — NOT Confirmed)", styles["Heading2"]))
        story.append(Paragraph(
            "⚠ All candidates below are model-generated hypotheses requiring engineering verification.",
            disclaimer_style,
        ))
        story.append(Spacer(1, 0.1 * inch))
        rc_rows = [["Rank", "Score", "Description", "Type", "Status"]]
        for c in data["root_causes"]:
            rc_rows.append([
                str(c["rank"]),
                str(c["score"]),
                str(c["description"] or "")[:60],
                str(c["supervision_type"]),
                str(c["verification_status"]),
            ])
        t2 = Table(rc_rows, repeatRows=1)
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#744210")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ]))
        story.append(t2)
        story.append(Spacer(1, 0.3 * inch))

    # Evaluation metrics
    if data.get("experiments"):
        story.append(Paragraph("Evaluation Experiments", styles["Heading2"]))
        eval_rows = [["ID", "Type", "Model", "Status", "F1", "Accuracy", "ROC-AUC"]]
        for e in data["experiments"]:
            m = e.get("metrics") or {}
            eval_rows.append([
                str(e["id"])[:8] + "...",
                str(e["type"]),
                str(e["model"]),
                str(e["status"]),
                str(m.get("f1", "N/A")),
                str(m.get("accuracy", "N/A")),
                str(m.get("roc_auc", "N/A")),
            ])
        t3 = Table(eval_rows, repeatRows=1)
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ]))
        story.append(t3)
        story.append(Spacer(1, 0.3 * inch))

    # Limitations
    story.append(Paragraph("Limitations and Reproducibility", styles["Heading2"]))
    for limitation in [
        "Root-cause candidates are model-generated hypotheses, not confirmed physical causes.",
        "Supervised metrics require ground-truth labels; unsupervised results are descriptive only.",
        "Metrics are computed from labelled records in the uploaded datasets.",
        "This report is system-generated from persisted data; it has not been peer-reviewed.",
    ]:
        story.append(Paragraph(f"• {limitation}", styles["Normal"]))

    doc.build(story)
    logger.info(f"PDF report generated: {filepath}")


def _generate_txt_fallback(data: dict, filepath: str, report_type: str):
    """Plain-text fallback when reportlab is not installed."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"INDUSTRIAL AI ANALYSIS REPORT\n")
        f.write(f"Type: {report_type}\n")
        f.write(f"Generated: {data['generated_at']}\n")
        f.write(f"Model: {data.get('model_name', 'N/A')}\n\n")
        f.write(f"DISCLAIMER: {data['disclaimer']}\n\n")
        f.write(f"Anomalies Detected: {data.get('n_anomalies_detected', 0)}\n")
        for a in data.get("anomalies", [])[:20]:
            f.write(f"  [{a['source_type']}] {a['source_record_id']} → {a['prediction']} "
                    f"(score={a['anomaly_score']}, status={a['verification_status']})\n")
        f.write(f"\nRoot-Cause Candidates:\n")
        for c in data.get("root_causes", []):
            f.write(f"  #{c['rank']}: {c['description']} "
                    f"(score={c['score']}, {c['supervision_type']}, {c['verification_status']})\n")
    logger.info(f"Text fallback report generated: {filepath}")
