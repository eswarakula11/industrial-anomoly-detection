"""Dataset inspection service — auto-inspects uploaded files and generates schema reports.

This module inspects tabular, image, and text files to detect columns, data types,
missing values, duplicates, and suggests column roles (heuristics only — user must confirm).
"""

import os
import re
import logging
from typing import Any

logger = logging.getLogger("industrial_ai.inspection")


def inspect_file(filepath: str, file_type: str) -> dict[str, Any]:
    """Inspect a single file and return a report."""
    ext = filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""

    if ext in ("csv", "xlsx", "json", "parquet"):
        return inspect_tabular(filepath, ext)
    elif ext in ("jpg", "jpeg", "png", "tiff", "bmp"):
        return inspect_image(filepath)
    elif ext in ("txt", "docx", "pdf"):
        return inspect_text(filepath, ext)
    else:
        return {"file_type": "unknown", "message": f"Cannot inspect file type: {ext}"}


def inspect_tabular(filepath: str, ext: str) -> dict[str, Any]:
    """Inspect a tabular data file using pandas."""
    import pandas as pd

    # Read file
    if ext == "csv":
        df = pd.read_csv(filepath)
    elif ext == "xlsx":
        df = pd.read_excel(filepath)
    elif ext == "json":
        df = pd.read_json(filepath)
    elif ext == "parquet":
        df = pd.read_parquet(filepath)
    else:
        return {"error": f"Unsupported tabular format: {ext}"}

    # Build column report
    columns = []
    for col in df.columns:
        col_data = df[col]
        sample = col_data.dropna().head(5).tolist()
        # Convert numpy types to Python types for JSON
        sample = [_convert_json_safe(v) for v in sample]

        columns.append({
            "column_name": str(col),
            "dtype": str(col_data.dtype),
            "n_missing": int(col_data.isna().sum()),
            "n_unique": int(col_data.nunique()),
            "sample_values": sample,
            "suggested_role": suggest_column_role(str(col), str(col_data.dtype), col_data),
        })

    # Detect timestamp range
    time_range = None
    for col in df.columns:
        if "time" in str(col).lower() or "date" in str(col).lower():
            try:
                ts = pd.to_datetime(df[col], errors="coerce").dropna()
                if len(ts) > 0:
                    time_range = {"start": str(ts.min()), "end": str(ts.max()), "column": str(col)}
                    break
            except Exception:
                pass

    # Unique machine IDs (heuristic)
    unique_machines = None
    for col in df.columns:
        col_lower = str(col).lower()
        if "machine" in col_lower and "id" in col_lower:
            unique_machines = int(df[col].nunique())
            break

    return {
        "file_type": "tabular",
        "format": ext,
        "n_records": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_duplicates": int(df.duplicated().sum()),
        "columns": columns,
        "time_range": time_range,
        "unique_machine_ids": unique_machines,
        "label_distribution": _get_label_distribution(df),
    }


def inspect_image(filepath: str) -> dict[str, Any]:
    """Inspect an image file for dimensions and format."""
    try:
        from PIL import Image as PILImage

        img = PILImage.open(filepath)
        return {
            "file_type": "image",
            "format": img.format,
            "width": img.width,
            "height": img.height,
            "channels": len(img.getbands()),
            "mode": img.mode,
        }
    except ImportError:
        return {"file_type": "image", "message": "Pillow not installed — cannot inspect image details"}
    except Exception as e:
        return {"file_type": "image", "error": str(e)}


def inspect_text(filepath: str, ext: str) -> dict[str, Any]:
    """Inspect a text file for length statistics."""
    text = ""

    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    elif ext == "docx":
        try:
            from docx import Document as DocxDocument

            doc = DocxDocument(filepath)
            text = "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            return {"file_type": "text", "format": ext, "message": "python-docx not installed"}
    elif ext == "pdf":
        try:
            import pdfplumber

            with pdfplumber.open(filepath) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        except ImportError:
            return {"file_type": "text", "format": ext, "message": "pdfplumber not installed"}
    else:
        return {"file_type": "text", "error": f"Unsupported text format: {ext}"}

    lines = [l for l in text.split("\n") if l.strip()]
    return {
        "file_type": "text",
        "format": ext,
        "total_chars": len(text),
        "total_lines": len(lines),
        "avg_line_length": float(sum(len(l) for l in lines) / max(len(lines), 1)),
        "n_records": len(lines) if lines else 1,
    }


def suggest_column_role(col_name: str, dtype: str, col_data) -> str | None:
    """Heuristically suggest a role for a column. These are SUGGESTIONS only — user must confirm."""
    name_lower = col_name.lower()

    # Timestamp
    if "time" in name_lower or "date" in name_lower:
        return "timestamp"

    # Machine ID
    if "machine" in name_lower and "id" in name_lower:
        return "machine_id"

    # Component ID
    if "component" in name_lower and "id" in name_lower:
        return "component_id"

    # Sensor ID
    if "sensor" in name_lower and "id" in name_lower:
        return "sensor_id"

    # Inspection ID
    if "inspection" in name_lower or "event" in name_lower:
        if "id" in name_lower:
            return "inspection_id"

    # Labels
    if "label" in name_lower or "anomaly" in name_lower:
        if col_data.nunique() <= 10:
            return "anomaly_label"
    if "defect" in name_lower and "label" in name_lower:
        return "defect_label"
    if "root" in name_lower and "cause" in name_lower:
        return "root_cause_label"

    # Image path
    if "image" in name_lower or "path" in name_lower or "img" in name_lower:
        sample = str(col_data.dropna().iloc[0]) if len(col_data.dropna()) > 0 else ""
        if any(ext in sample.lower() for ext in [".jpg", ".png", ".tiff", ".bmp"]):
            return "image_path"

    # Text columns
    if dtype == "object":
        avg_len = col_data.dropna().astype(str).str.len().mean() if len(col_data.dropna()) > 0 else 0
        if avg_len > 50:
            if "description" in name_lower or "fault" in name_lower:
                return "fault_description"
            if "action" in name_lower or "maintenance" in name_lower:
                return "maintenance_action"
            if "maintenance" in name_lower:
                return "maintenance_description"

    # Sensor columns (numeric, not labels)
    if "float" in dtype or "int" in dtype:
        if col_data.nunique() > 10:
            return "sensor_column"

    return None


def _get_label_distribution(df) -> dict | None:
    """Get distribution of likely label columns."""
    for col in df.columns:
        name_lower = str(col).lower()
        if "label" in name_lower or "anomaly" in name_lower:
            if df[col].nunique() <= 10:
                return {str(k): int(v) for k, v in df[col].value_counts().items()}
    return None


def _convert_json_safe(value: Any) -> Any:
    """Convert numpy types to JSON-serializable Python types."""
    try:
        import numpy as np

        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.ndarray,)):
            return value.tolist()
        if pd is not None and isinstance(value, pd.Timestamp):
            return str(value)
    except Exception:
        pass
    if isinstance(value, float):
        import math
        if math.isnan(value):
            return None
    return value


# Keep pandas reference for _convert_json_safe
try:
    import pandas as pd  # noqa: F401
except ImportError:
    pd = None
