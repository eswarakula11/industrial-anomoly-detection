"""Statistical and graph-neighborhood anomaly detection on uploaded CSV records."""

import json
import logging
import os
from collections import OrderedDict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger("industrial_ai.tabular_anomaly")

SUPPORTED_METHODS = ("limits", "zscore", "iqr", "multivariate", "graph")
DEFAULT_OPTIONS = {
    "methods": list(SUPPORTED_METHODS),
    "limits": {},
    "score_threshold": 0.5,
    "z_score_threshold": 2.0,
    "iqr_multiplier": 1.5,
    "multivariate_threshold": 2.5,
    "graph_deviation_threshold": 2.0,
    "n_neighbors": 5,
}
LABEL_NAME_TOKENS = (
    "label", "anomaly", "class", "target", "defect", "failure",
    "maintenance_required", "ground_truth", "is_fault",
)
IDENTIFIER_NAME_TOKENS = (
    "id", "index", "serial", "timestamp", "datetime", "date", "time",
    "sequence", "row_number", "record_number",
)
_DETECTION_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()


def load_uploaded_frame(db, dataset_id: str) -> tuple[pd.DataFrame, list[str]]:
    """Read the selected dataset's uploaded CSV files in their original row order."""
    from app.db.models.dataset import Dataset, DatasetFile

    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise ValueError(f"Dataset {dataset_id} was not found.")

    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == dataset_id).all()
    csv_files = [
        item for item in files
        if (item.original_filename or item.filepath).lower().endswith(".csv")
    ]
    if not csv_files:
        raise ValueError("This dataset has no uploaded CSV files to analyze.")

    frames = []
    filenames = []
    for item in csv_files:
        if not os.path.isfile(item.filepath):
            filename = item.original_filename or item.filename
            raise ValueError(f"Uploaded CSV file is missing: {filename}")
        try:
            frame = pd.read_csv(item.filepath)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            logger.warning("Could not read uploaded CSV %s: %s", item.original_filename, exc)
            raise ValueError(f"Unable to read CSV '{item.original_filename}': {exc}") from exc
        frames.append(frame)
        filenames.append(item.original_filename or item.filename)

    if not frames:
        raise ValueError("No readable CSV files were found.")
    return pd.concat(frames, ignore_index=True, sort=False), filenames


def inspect_uploaded_frame(frame: pd.DataFrame) -> dict[str, Any]:
    numeric = frame.select_dtypes(include=[np.number]).columns.tolist()
    datetime_columns = _datetime_columns(frame)
    categorical = [
        column for column in frame.columns
        if column not in numeric and column not in datetime_columns
    ]
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": [str(column) for column in frame.columns],
        "missing_values": int(frame.isna().sum().sum()),
        "missing_by_column": {
            str(column): int(count) for column, count in frame.isna().sum().items()
        },
        "numerical_features": [str(column) for column in numeric],
        "sensor_features": [str(column) for column in _identify_sensor_columns(frame)],
        "categorical_features": [str(column) for column in categorical],
        "datetime_features": [str(column) for column in datetime_columns],
        "preview": _records_json_safe(frame.head(10)),
    }


def normalize_detection_options(options: dict | None = None) -> dict[str, Any]:
    """Validate and normalize user-selected methods, thresholds, and operating limits."""
    submitted = options or {}
    normalized = {**DEFAULT_OPTIONS, **submitted}
    normalized["methods"] = list(dict.fromkeys(normalized.get("methods") or []))
    if not normalized["methods"]:
        raise ValueError("Select at least one anomaly detection method.")
    unsupported = sorted(set(normalized["methods"]) - set(SUPPORTED_METHODS))
    if unsupported:
        raise ValueError(f"Unsupported detection methods: {', '.join(unsupported)}.")

    for name in (
        "score_threshold",
        "z_score_threshold",
        "iqr_multiplier",
        "multivariate_threshold",
        "graph_deviation_threshold",
    ):
        try:
            normalized[name] = float(normalized[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number.") from exc
        if not np.isfinite(normalized[name]):
            raise ValueError(f"{name} must be finite.")

    if not 0.0 <= normalized["score_threshold"] <= 1.0:
        raise ValueError("score_threshold must be between 0 and 1.")
    for name in (
        "z_score_threshold",
        "iqr_multiplier",
        "multivariate_threshold",
        "graph_deviation_threshold",
    ):
        if normalized[name] <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    try:
        normalized["n_neighbors"] = int(normalized["n_neighbors"])
    except (TypeError, ValueError) as exc:
        raise ValueError("n_neighbors must be an integer.") from exc
    if not 1 <= normalized["n_neighbors"] <= 50:
        raise ValueError("n_neighbors must be between 1 and 50.")

    if not isinstance(normalized.get("limits"), dict):
        raise ValueError("limits must be an object keyed by numerical sensor column.")
    clean_limits = {}
    for column, bounds in normalized["limits"].items():
        if not isinstance(bounds, dict):
            raise ValueError(f"Limits for '{column}' must include min and/or max.")
        clean_bounds = {}
        for bound in ("min", "max"):
            value = bounds.get(bound)
            if value is not None and value != "":
                try:
                    clean_bounds[bound] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"The {bound} limit for '{column}' must be numeric.") from exc
                if not np.isfinite(clean_bounds[bound]):
                    raise ValueError(f"The {bound} limit for '{column}' must be finite.")
        if clean_bounds:
            if (
                "min" in clean_bounds
                and "max" in clean_bounds
                and clean_bounds["min"] > clean_bounds["max"]
            ):
                raise ValueError(f"The minimum limit for '{column}' exceeds its maximum.")
            clean_limits[str(column)] = clean_bounds
    normalized["limits"] = clean_limits
    return normalized


def cache_dataset_detection(
    db,
    dataset_id: str,
    options: dict,
    result: dict,
    filenames: list[str],
) -> None:
    """Keep a small server-side result cache for matching LLM explanations."""
    from app.db.models.dataset import DatasetFile

    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == dataset_id).all()
    signature = _file_signature(files)
    key = _cache_key(dataset_id, options, signature)
    _DETECTION_CACHE[key] = {
        "records": {
            record["row_id"]: record for record in result["records"]
        },
        "feature_baselines": result["feature_baselines"],
        "selected_methods": result["selected_methods"],
        "options": options,
        "source_files": filenames,
    }
    _DETECTION_CACHE.move_to_end(key)
    while len(_DETECTION_CACHE) > 3:
        _DETECTION_CACHE.popitem(last=False)


def get_cached_dataset_detection(
    db,
    dataset_id: str,
    options: dict,
) -> dict[str, Any] | None:
    from app.db.models.dataset import DatasetFile

    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == dataset_id).all()
    key = _cache_key(dataset_id, options, _file_signature(files))
    result = _DETECTION_CACHE.get(key)
    if result is not None:
        _DETECTION_CACHE.move_to_end(key)
    return result


def detect_dataset_anomalies(
    frame: pd.DataFrame,
    options: dict | None = None,
) -> dict[str, Any]:
    """Score each uploaded record with selected statistical and graph methods."""
    settings = normalize_detection_options(options)
    if len(frame) < 2:
        raise ValueError("At least two dataset records are required for anomaly detection.")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The uploaded CSV contains no records or columns.")

    sensor_columns = _identify_sensor_columns(frame)
    if not sensor_columns:
        raise ValueError(
            "No numerical sensor features were found. Upload numeric measurements "
            "and exclude ID, label, and date/time columns."
        )
    unexpected_limits = set(settings["limits"]) - set(sensor_columns)
    if unexpected_limits:
        raise ValueError(
            "Operating limits reference columns that are not numerical sensor features: "
            + ", ".join(sorted(unexpected_limits))
        )

    raw_values = (
        frame[sensor_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    sensor_columns = [column for column in sensor_columns if raw_values[column].notna().any()]
    raw_values = raw_values[sensor_columns]
    if not sensor_columns:
        raise ValueError("All detected numerical sensor columns contain missing values.")

    medians = raw_values.median()
    values = raw_values.fillna(medians).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Sensor preprocessing could not produce finite numeric values.")

    means = values.mean(axis=0)
    stds = values.std(axis=0)
    stds[stds <= np.finfo(float).eps] = 1.0
    z_values = (values - means) / stds

    feature_centers = np.median(values, axis=0)
    q1 = np.quantile(values, 0.25, axis=0)
    q3 = np.quantile(values, 0.75, axis=0)
    iqrs = q3 - q1
    mad_scales = 1.4826 * np.median(np.abs(values - feature_centers), axis=0)
    robust_scales = np.where(iqrs > np.finfo(float).eps, iqrs, mad_scales)
    robust_scales = np.where(robust_scales > np.finfo(float).eps, robust_scales, stds)
    robust_scales = np.where(robust_scales > np.finfo(float).eps, robust_scales, 1.0)
    robust_z = (values - feature_centers) / robust_scales
    normalized_features = robust_z.astype(np.float32)

    edges, neighbor_indices = _build_similarity_graph(
        normalized_features,
        settings["n_neighbors"],
    )
    neighbor_medians = _neighbor_feature_medians(values, neighbor_indices)
    neighbor_deviations = np.abs(values - neighbor_medians) / robust_scales

    n_records = len(frame)
    scores_by_method: dict[str, np.ndarray] = {}
    reasons_by_record: list[list[str]] = [[] for _ in range(n_records)]
    important_by_record: list[list[dict[str, Any]]] = [[] for _ in range(n_records)]
    method_names = {
        "limits": "Operating limits",
        "zscore": "Z-score",
        "iqr": "IQR",
        "multivariate": "Multivariate sensor deviation",
        "graph": "Graph-neighbor deviation",
    }
    active_methods = settings["methods"]

    if "limits" in active_methods:
        scores_by_method["limits"] = _limit_detection(
            values, sensor_columns, settings["limits"], robust_scales, reasons_by_record,
            important_by_record,
        )
    if "zscore" in active_methods:
        scores_by_method["zscore"] = _zscore_detection(
            values,
            z_values,
            sensor_columns,
            settings["z_score_threshold"],
            reasons_by_record,
            important_by_record,
        )
    if "iqr" in active_methods:
        scores_by_method["iqr"] = _iqr_detection(
            values,
            sensor_columns,
            q1,
            q3,
            iqrs,
            settings["iqr_multiplier"],
            reasons_by_record,
            important_by_record,
        )
    if "multivariate" in active_methods:
        scores_by_method["multivariate"] = _multivariate_detection(
            robust_z,
            sensor_columns,
            settings["multivariate_threshold"],
            reasons_by_record,
            important_by_record,
        )
    if "graph" in active_methods:
        scores_by_method["graph"] = _graph_detection(
            neighbor_deviations,
            sensor_columns,
            settings["graph_deviation_threshold"],
            reasons_by_record,
            important_by_record,
        )

    method_scores = np.column_stack(list(scores_by_method.values()))
    scores = method_scores.max(axis=1)
    predictions = (scores > 0) & (scores >= settings["score_threshold"])
    for row_index in np.flatnonzero(predictions):
        if not reasons_by_record[row_index]:
            strongest_method_index = int(np.argmax(method_scores[row_index]))
            strongest_method = list(scores_by_method)[strongest_method_index]
            reasons_by_record[row_index].append(
                f"Combined sensor deviation exceeded the score cutoff; strongest signal: "
                f"{method_names[strongest_method]}."
            )

    original_rows = _records_json_safe(frame)
    records = []
    for row_index, row in enumerate(original_rows):
        feature_details = important_by_record[row_index]
        for detail in feature_details:
            column = detail["feature"]
            if detail["value"] is None:
                detail["value"] = _json_safe(raw_values.iloc[row_index][column])
            if detail["baseline"] is None:
                detail["baseline"] = _json_safe(medians[column])
        feature_details.sort(key=lambda item: item["deviation"], reverse=True)
        records.append({
            "row_id": row_index,
            "score": round(float(scores[row_index]), 6),
            "prediction": "POTENTIAL ANOMALY" if predictions[row_index] else "NORMAL",
            "row": row,
            "sensor_values": {
                str(column): _json_safe(raw_values.iloc[row_index][column])
                for column in sensor_columns
            },
            "detection_methods": _record_methods(
                row_index, active_methods, reasons_by_record[row_index], scores_by_method,
                settings,
            ),
            "method_scores": {
                method: round(float(values_for_method[row_index]), 6)
                for method, values_for_method in scores_by_method.items()
            },
            "important_features": feature_details[:5],
            "reason": "; ".join(reasons_by_record[row_index]) or "No selected detector exceeded its configured threshold.",
        })

    graph_nodes = [{
        "data": {
            "id": f"record-{record['row_id']}",
            "label": f"Row {record['row_id']}",
            "type": "anomaly" if record["prediction"] == "POTENTIAL ANOMALY" else "normal",
            "row_id": record["row_id"],
            "score": record["score"],
            "prediction": record["prediction"],
            "detection_methods": record["detection_methods"],
            "reason": record["reason"],
        },
    } for record in records]
    graph_edges = [{
        "data": {
            "id": f"similarity-{source}-{target}",
            "source": f"record-{source}",
            "target": f"record-{target}",
            "type": "SIMILAR",
            "weight": round(float(weight), 6),
        },
    } for source, target, weight in edges]

    n_anomalies = int(predictions.sum())
    return {
        "status": "completed",
        "detection_status": "completed",
        "detection_name": "Statistical sensor limits, outliers, and graph-neighbor analysis",
        "graph_method": "K-nearest-neighbor graph over robust-scaled uploaded sensor measurements",
        "selected_methods": active_methods,
        "method_names": {method: method_names[method] for method in active_methods},
        "method_status": {
            "limits": (
                f"{len(settings['limits'])} sensor operating limit(s) configured."
                if settings["limits"] else "No operating limits configured."
            ),
        },
        "options": settings,
        "sensor_columns": [str(column) for column in sensor_columns],
        "label_columns_excluded": [
            str(column) for column in frame.columns if _is_label_column(column)
        ],
        "threshold": settings["score_threshold"],
        "dataset": inspect_uploaded_frame(frame),
        "summary": {
            "total_records": int(n_records),
            "normal_records": int(n_records - n_anomalies),
            "anomalies": n_anomalies,
            "anomaly_percentage": round(n_anomalies * 100.0 / n_records, 2),
        },
        "records": records,
        "graph": {"nodes": graph_nodes, "edges": graph_edges},
        "feature_baselines": {
            str(column): _json_safe(medians[column]) for column in sensor_columns
        },
    }


def _identify_sensor_columns(frame: pd.DataFrame) -> list:
    datetime_columns = set(_datetime_columns(frame))
    return [
        column for column in frame.select_dtypes(include=[np.number]).columns
        if column not in datetime_columns
        and not _is_label_column(column)
        and not _is_identifier_column(column)
    ]


def _is_label_column(column: Any) -> bool:
    name = str(column).strip().lower().replace("-", "_").replace(" ", "_")
    return any(token in name for token in LABEL_NAME_TOKENS)


def _is_identifier_column(column: Any) -> bool:
    name = str(column).strip().lower().replace("-", "_").replace(" ", "_")
    pieces = name.split("_")
    return any(token in pieces for token in IDENTIFIER_NAME_TOKENS)


def _datetime_columns(frame: pd.DataFrame) -> list:
    columns = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            columns.append(column)
            continue
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            continue
        sample = series.dropna().astype(str).head(100)
        if sample.empty or not sample.str.contains(r"[-/:T]", regex=True).any():
            continue
        parsed = pd.to_datetime(series, format="mixed", errors="coerce", utc=True)
        if float(parsed.notna().mean()) >= 0.8:
            columns.append(column)
    return columns


def _build_similarity_graph(
    features: np.ndarray,
    requested_neighbors: int,
) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    n_records = features.shape[0]
    n_neighbors = min(requested_neighbors, n_records - 1)
    neighbors = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    neighbors.fit(features)
    distances, indices = neighbors.kneighbors(features)
    edge_weights = {}
    neighbor_indices = np.empty((n_records, n_neighbors), dtype=np.int64)
    for source in range(n_records):
        neighbors_for_source = [
            (float(distance), int(target))
            for distance, target in zip(distances[source], indices[source])
            if int(target) != source
        ][:n_neighbors]
        for position, (distance, target) in enumerate(neighbors_for_source):
            neighbor_indices[source, position] = target
            left, right = sorted((source, target))
            edge_weights[(left, right)] = 1.0 / (1.0 + distance)
    edges = [
        (left, right, weight) for (left, right), weight in edge_weights.items()
    ]
    return edges, neighbor_indices


def _neighbor_feature_medians(values: np.ndarray, neighbor_indices: np.ndarray) -> np.ndarray:
    neighbor_rows = values[neighbor_indices]
    return np.median(neighbor_rows, axis=1)


def _limit_detection(
    values: np.ndarray,
    columns: list,
    limits: dict,
    scales: np.ndarray,
    reasons: list[list[str]],
    important: list[list[dict[str, Any]]],
) -> np.ndarray:
    scores = np.zeros(values.shape[0], dtype=np.float64)
    for column_index, column in enumerate(columns):
        bounds = limits.get(str(column), {})
        if not bounds:
            continue
        column_scores = np.zeros(values.shape[0], dtype=np.float64)
        for row_index, value in enumerate(values[:, column_index]):
            bound_name = None
            bound_value = None
            excess = 0.0
            if "min" in bounds and value < bounds["min"]:
                bound_name, bound_value = "lower", bounds["min"]
                excess = bounds["min"] - value
            elif "max" in bounds and value > bounds["max"]:
                bound_name, bound_value = "upper", bounds["max"]
                excess = value - bounds["max"]
            if bound_name is None:
                continue
            severity = _exceedance_score(excess, scales[column_index])
            column_scores[row_index] = severity
            reasons[row_index].append(
                f"{column} exceeded its configured {bound_name} limit "
                f"{_format_number(bound_value)} (observed {_format_number(value)})."
            )
            _add_feature(
                important, row_index, column, value, bound_value, excess / scales[column_index]
            )
        scores = np.maximum(scores, column_scores)
    return scores


def _zscore_detection(
    values: np.ndarray,
    z_values: np.ndarray,
    columns: list,
    threshold: float,
    reasons: list[list[str]],
    important: list[list[dict[str, Any]]],
) -> np.ndarray:
    absolute_z = np.abs(z_values)
    scores = np.max(absolute_z / (absolute_z + threshold), axis=1)
    for row_index, column_index in zip(*np.where(absolute_z >= threshold)):
        z_score = float(absolute_z[row_index, column_index])
        reasons[row_index].append(
            f"{columns[column_index]} is statistically unusual "
            f"(|z|={z_score:.2f}; configured limit {threshold:.2f})."
        )
        _add_feature(
            important,
            row_index,
            columns[column_index],
            values[row_index, column_index],
            float(values[:, column_index].mean()),
            z_score,
        )
    return scores


def _iqr_detection(
    values: np.ndarray,
    columns: list,
    q1: np.ndarray,
    q3: np.ndarray,
    iqrs: np.ndarray,
    multiplier: float,
    reasons: list[list[str]],
    important: list[list[dict[str, Any]]],
) -> np.ndarray:
    lower_fences = q1 - multiplier * iqrs
    upper_fences = q3 + multiplier * iqrs
    scores = np.zeros(values.shape[0], dtype=np.float64)
    for column_index, column in enumerate(columns):
        if iqrs[column_index] <= np.finfo(float).eps:
            continue
        outside = (values[:, column_index] < lower_fences[column_index]) | (
            values[:, column_index] > upper_fences[column_index]
        )
        for row_index in np.flatnonzero(outside):
            value = values[row_index, column_index]
            fence = (
                lower_fences[column_index]
                if value < lower_fences[column_index]
                else upper_fences[column_index]
            )
            excess = abs(value - fence)
            severity = _exceedance_score(excess, iqrs[column_index] * multiplier)
            scores[row_index] = max(scores[row_index], severity)
            reasons[row_index].append(
                f"{column} is an IQR outlier (observed {_format_number(value)}; "
                f"fences [{_format_number(lower_fences[column_index])}, "
                f"{_format_number(upper_fences[column_index])}])."
            )
            _add_feature(
                important,
                row_index,
                column,
                value,
                float(np.median(values[:, column_index])),
                excess / iqrs[column_index],
            )
    return scores


def _multivariate_detection(
    robust_z: np.ndarray,
    columns: list,
    threshold: float,
    reasons: list[list[str]],
    important: list[list[dict[str, Any]]],
) -> np.ndarray:
    distances = np.sqrt(np.mean(np.square(robust_z), axis=1))
    scores = distances / (distances + threshold)
    for row_index in np.flatnonzero(distances >= threshold):
        contributions = np.abs(robust_z[row_index])
        largest = np.argsort(contributions)[::-1][:3]
        feature_names = ", ".join(str(columns[index]) for index in largest if contributions[index] > 0)
        reasons[row_index].append(
            f"Multiple sensor parameters show abnormal behavior "
            f"(robust multivariate deviation {distances[row_index]:.2f}; "
            f"largest contributions: {feature_names or 'combined features'})."
        )
        for column_index in largest:
            _add_feature(
                important,
                row_index,
                columns[column_index],
                None,
                None,
                float(contributions[column_index]),
            )
    return scores


def _graph_detection(
    neighbor_deviations: np.ndarray,
    columns: list,
    threshold: float,
    reasons: list[list[str]],
    important: list[list[dict[str, Any]]],
) -> np.ndarray:
    distances = np.sqrt(np.mean(np.square(neighbor_deviations), axis=1))
    scores = distances / (distances + threshold)
    for row_index in np.flatnonzero(distances >= threshold):
        feature_index = int(np.argmax(neighbor_deviations[row_index]))
        reasons[row_index].append(
            f"Node behavior differs significantly from graph neighbors "
            f"(deviation {distances[row_index]:.2f}; largest difference: "
            f"{columns[feature_index]})."
        )
        for column_index in np.argsort(neighbor_deviations[row_index])[::-1][:3]:
            _add_feature(
                important,
                row_index,
                columns[column_index],
                None,
                None,
                float(neighbor_deviations[row_index, column_index]),
            )
    return scores


def _exceedance_score(excess: float, scale: float) -> float:
    safe_scale = max(float(scale), np.finfo(float).eps)
    return 0.5 + 0.5 * (float(excess) / (float(excess) + safe_scale))


def _add_feature(
    important: list[list[dict[str, Any]]],
    row_index: int,
    column: Any,
    value: Any,
    baseline: Any,
    deviation: float,
) -> None:
    current = next(
        (item for item in important[row_index] if item["feature"] == str(column)),
        None,
    )
    if current is None:
        important[row_index].append({
            "feature": str(column),
            "value": _json_safe(value),
            "baseline": _json_safe(baseline),
            "deviation": round(float(deviation), 4),
        })
    else:
        current["deviation"] = max(current["deviation"], round(float(deviation), 4))


def _record_methods(
    row_index: int,
    active_methods: list[str],
    reasons: list[str],
    scores_by_method: dict[str, np.ndarray],
    options: dict,
) -> list[str]:
    methods = []
    for method, scores in scores_by_method.items():
        if scores[row_index] >= options["score_threshold"] and scores[row_index] > 0:
            methods.append(method)
    if reasons and not methods:
        methods = [
            method for method in active_methods
            if method in scores_by_method and scores_by_method[method][row_index] > 0
        ]
    return methods


def _file_signature(files: list) -> tuple:
    return tuple(
        (
            str(item.id),
            item.checksum,
            item.file_size,
            os.path.getmtime(item.filepath) if os.path.isfile(item.filepath) else None,
        )
        for item in files
    )


def _cache_key(dataset_id: str, options: dict, signature: tuple) -> tuple:
    return (
        dataset_id,
        json.dumps(options, sort_keys=True, separators=(",", ":")),
        signature,
    )


def _records_json_safe(frame: pd.DataFrame) -> list[dict]:
    return [
        {str(key): _json_safe(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _json_safe(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _format_number(value: Any) -> str:
    return f"{float(value):.6g}"
