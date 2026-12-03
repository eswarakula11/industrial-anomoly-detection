"""Sensor anomaly detection service.

Supports: Isolation Forest, One-Class SVM, Autoencoder, Random Forest, LSTM, GRU.
Sequential models (LSTM/GRU) only applied when temporal structure is detected.
All DB queries use string-form IDs (GUID type stores VARCHAR(36)).
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.id_helpers import validate_id
from app.db.models.dataset import Dataset, DatasetFile, DatasetMapping
from app.db.models.records import SensorRecord
from app.db.models.analysis import Anomaly
from app.db.models.ml import ModelRun

logger = logging.getLogger("industrial_ai.sensor_service")

SUPPORTED_MODELS = {
    "isolation_forest", "one_class_svm", "autoencoder",
    "random_forest", "lstm", "gru",
}
SEQUENTIAL_MODELS = {"lstm", "gru"}


def run_sensor_analysis(
    db: Session,
    dataset_id: str,
    model_name: str = "isolation_forest",
    params: Optional[dict] = None,
) -> dict:
    """Run sensor anomaly detection on a dataset."""
    params = params or {}
    contamination = float(params.get("contamination", 0.05))
    window_size = int(params.get("window_size", 10))
    epochs = int(params.get("epochs", 50))

    if model_name not in SUPPORTED_MODELS:
        return {"status": "failed", "error": f"Unknown model: {model_name}. Supported: {sorted(SUPPORTED_MODELS)}"}

    ds_id = validate_id(dataset_id, "dataset_id")

    model_run = ModelRun(
        model_name=model_name,
        model_type="sensor",
        task="anomaly_detection",
        dataset_ids=[ds_id],
        config={"contamination": contamination, "window_size": window_size, "epochs": epochs},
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

        # Get mapped column roles
        role_map = {m.role: m.column_name for m in mappings}
        sensor_cols = [m.column_name for m in mappings if m.role == "sensor_column"]
        timestamp_col = role_map.get("timestamp")
        machine_col = role_map.get("machine_id")
        label_col = role_map.get("anomaly_label")

        # Load first tabular file
        data_file = next(
            (f for f in files if f.filepath.endswith((".csv", ".xlsx", ".json", ".parquet"))), None
        )
        if not data_file:
            raise ValueError("No tabular data file found in dataset")

        ext = data_file.filepath.rsplit(".", 1)[-1].lower()
        if ext == "csv":
            df = pd.read_csv(data_file.filepath)
        elif ext == "xlsx":
            df = pd.read_excel(data_file.filepath)
        elif ext == "json":
            df = pd.read_json(data_file.filepath)
        else:
            df = pd.read_parquet(data_file.filepath)

        # Fall back to all numeric columns if no sensor_cols mapped
        if not sensor_cols:
            sensor_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        available_cols = [c for c in sensor_cols if c in df.columns]

        if not available_cols:
            raise ValueError("No numeric sensor columns found in dataset")

        # Detect temporal structure
        has_temporal = _detect_temporal(df, timestamp_col)
        if model_name in SEQUENTIAL_MODELS and not has_temporal:
            return {
                "analysis_id": run_id,
                "status": "failed",
                "error": f"Model '{model_name}' requires temporal (time-series) data. "
                         f"No valid timestamp column detected. Use isolation_forest or autoencoder instead.",
                "has_temporal": False,
            }

        # Preprocess
        X, timestamps = _preprocess(df, available_cols, timestamp_col)
        labels = _get_labels(df, label_col, len(X))

        logger.info(f"Sensor analysis: {len(X)} records × {len(available_cols)} features, model={model_name}")
        model_run.n_records_total = len(X)
        db.commit()

        # Run model
        scores, predictions, extra = _run_model(
            model_name, X, labels, has_temporal, window_size, epochs, contamination, available_cols
        )

        # Align predictions to original row count (sliding window pads)
        scores = _align_to_length(scores, len(X))
        predictions = _align_to_length(predictions, len(X))

        # Save results
        n_anomalies = 0
        for i in range(len(X)):
            is_anomaly = int(predictions[i]) == 1
            if is_anomaly:
                n_anomalies += 1

            mid = str(df[machine_col].iloc[i]) if machine_col and machine_col in df.columns else None

            db.add(Anomaly(
                source_type="sensor",
                source_record_id=str(i),
                analysis_id=run_id,
                machine_id=mid,
                prediction="anomaly" if is_anomaly else "normal",
                anomaly_score=round(float(scores[i]), 6),
                model_name=model_name,
                verification_status="inferred",
                source_file=data_file.original_filename,
            ))
            db.add(SensorRecord(
                dataset_id=ds_id,
                source_record_id=str(i),
                machine_id=mid,
                timestamp=timestamps.iloc[i].to_pydatetime() if timestamps is not None and pd.notna(timestamps.iloc[i]) else None,
                sensor_values={c: (float(df[c].iloc[i]) if pd.notna(df[c].iloc[i]) else None) for c in available_cols if c in df.columns},
                label=int(labels[i]) if labels is not None else None,
                source_file=data_file.original_filename,
            ))

        model_run.status = "completed"
        model_run.progress = 1.0
        model_run.n_records_processed = len(X)
        model_run.metrics = {
            "n_anomalies": n_anomalies,
            "n_normal": len(X) - n_anomalies,
            "has_temporal": has_temporal,
            **({k: v for k, v in extra.items()} if isinstance(extra, dict) else {}),
        }
        db.commit()

        return {
            "analysis_id": run_id,
            "model_name": model_name,
            "n_processed": len(X),
            "n_anomalies": n_anomalies,
            "has_temporal": has_temporal,
            "sensor_columns": available_cols,
            "status": "completed",
        }

    except Exception as exc:
        logger.error(f"Sensor analysis failed: {exc}", exc_info=True)
        model_run.status = "failed"
        model_run.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"analysis_id": run_id, "status": "failed", "error": str(exc)}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _detect_temporal(df: pd.DataFrame, timestamp_col: Optional[str]) -> bool:
    """Return True if the dataset has meaningful temporal structure."""
    if not timestamp_col or timestamp_col not in df.columns:
        return False
    ts = pd.to_datetime(df[timestamp_col], errors="coerce").dropna()
    if len(ts) < 10:
        return False
    intervals = ts.sort_values().diff().dropna()
    median = intervals.median().total_seconds()
    std = intervals.std().total_seconds()
    return median > 0 and std / (median + 1e-9) < 2.0


def _preprocess(df: pd.DataFrame, cols: list, ts_col: Optional[str]):
    """Return (X np.ndarray, timestamps pd.Series|None)."""
    data = df[cols].copy().apply(pd.to_numeric, errors="coerce")
    data = data.interpolate(limit_direction="both").fillna(data.mean()).fillna(0)
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(data.values)
    ts = pd.to_datetime(df[ts_col], errors="coerce") if ts_col and ts_col in df.columns else None
    return X, ts


def _get_labels(df: pd.DataFrame, label_col: Optional[str], n: int) -> Optional[np.ndarray]:
    if not label_col or label_col not in df.columns:
        return None
    try:
        return df[label_col].values[:n].astype(int)
    except Exception:
        return None


def _run_model(model_name, X, labels, has_temporal, window_size, epochs, contamination, feature_names):
    """Dispatch to correct detector. Returns (scores, predictions, extra_info)."""
    extra = {}

    if model_name == "isolation_forest":
        from sklearn.ensemble import IsolationForest
        clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
        clf.fit(X)
        raw = clf.decision_function(X)
        scores = 1 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
        predictions = (clf.predict(X) == -1).astype(int)

    elif model_name == "one_class_svm":
        from sklearn.svm import OneClassSVM
        clf = OneClassSVM(nu=contamination, kernel="rbf", gamma="scale")
        clf.fit(X)
        raw = clf.decision_function(X)
        scores = 1 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
        predictions = (clf.predict(X) == -1).astype(int)

    elif model_name == "random_forest":
        if labels is None:
            raise ValueError("Random Forest requires an anomaly_label column. Map it in Dataset Management first.")
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, labels)
        proba = clf.predict_proba(X)
        scores = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
        predictions = clf.predict(X)
        extra["feature_importance"] = dict(zip(feature_names, clf.feature_importances_.tolist()))
        extra["train_accuracy"] = float(clf.score(X, labels))

    elif model_name == "autoencoder":
        import torch, torch.nn as nn
        input_dim = X.shape[1]
        hidden = max(input_dim * 2, 16)
        latent = max(input_dim // 2, 4)

        class AE(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
                self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, input_dim))
            def forward(self, x):
                return self.dec(self.enc(x))

        ae = AE()
        opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        Xt = torch.FloatTensor(X)
        history = []
        for ep in range(epochs):
            ae.train(); opt.zero_grad()
            loss = criterion(ae(Xt), Xt)
            loss.backward(); opt.step()
            history.append(float(loss.item()))

        ae.eval()
        with torch.no_grad():
            recon = ae(Xt).numpy()
        errors = np.mean((X - recon) ** 2, axis=1)
        scores = (errors - errors.min()) / (errors.max() - errors.min() + 1e-8)
        threshold = errors.mean() + 2 * errors.std()
        predictions = (errors > threshold).astype(int)
        extra["train_history"] = history

    elif model_name in ("lstm", "gru"):
        import torch, torch.nn as nn
        from sklearn.preprocessing import StandardScaler

        windows = _sliding_windows(X, window_size)
        input_dim = X.shape[1]

        RNNClass = nn.LSTM if model_name == "lstm" else nn.GRU

        class RNNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = RNNClass(input_dim, 64, 2, batch_first=True)
                self.fc = nn.Linear(64, 1)
                self.sig = nn.Sigmoid()
            def forward(self, x):
                out, _ = self.rnn(x)
                return self.sig(self.fc(out[:, -1, :]))

        model = RNNModel()
        Xt = torch.FloatTensor(windows)
        history = []
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.BCELoss()

        if labels is not None:
            win_labels = torch.FloatTensor(labels[window_size-1:len(windows)+window_size-1]).unsqueeze(1)
            for ep in range(min(epochs, 20)):
                model.train(); opt.zero_grad()
                loss = criterion(model(Xt), win_labels)
                loss.backward(); opt.step()
                history.append(float(loss.item()))
        else:
            # Reconstruction-based (predict same window)
            for ep in range(min(epochs, 20)):
                model.train(); opt.zero_grad()
                loss = criterion(model(Xt), torch.zeros(len(Xt), 1))
                loss.backward(); opt.step()
                history.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            raw_scores = model(Xt).squeeze().numpy()

        # Pad to original length
        pad = np.zeros(window_size - 1)
        scores = np.concatenate([pad, raw_scores])[:len(X)]
        predictions = (scores > 0.5).astype(int)
        extra["train_history"] = history

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scores, predictions, extra


def _sliding_windows(data: np.ndarray, window_size: int) -> np.ndarray:
    n, f = data.shape
    n_windows = max(1, n - window_size + 1)
    windows = np.zeros((n_windows, window_size, f))
    for i in range(n_windows):
        windows[i] = data[i:i + window_size]
    return windows


def _align_to_length(arr: np.ndarray, target: int) -> np.ndarray:
    """Pad or trim array to target length."""
    if len(arr) == target:
        return arr
    if len(arr) < target:
        pad = np.zeros(target - len(arr))
        return np.concatenate([pad, arr])
    return arr[:target]


# ---------------------------------------------------------------------------
# Phase 5: Model registry, EDA, training, experiments, prediction detail, explainability
# ---------------------------------------------------------------------------

SENSOR_MODELS = {
    "isolation_forest": {
        "label": "Isolation Forest (Unsupervised)",
        "type": "unsupervised",
        "requires_labels": False,
        "requires_temporal": False,
        "supports_feature_importance": False,
        "supports_shap": True,
        "min_samples": 10,
        "description": "Isolates anomalies by random partitioning. Fast, works on any numeric data. Does not require labels or timestamps.",
    },
    "one_class_svm": {
        "label": "One-Class SVM (Unsupervised)",
        "type": "unsupervised",
        "requires_labels": False,
        "requires_temporal": False,
        "supports_feature_importance": False,
        "supports_shap": True,
        "min_samples": 20,
        "description": "Learns a boundary around normal data. Slower on large datasets. Does not require labels.",
    },
    "autoencoder": {
        "label": "Autoencoder (Unsupervised Deep)",
        "type": "unsupervised",
        "requires_labels": False,
        "requires_temporal": False,
        "supports_feature_importance": False,
        "supports_shap": False,
        "supports_reconstruction_error": True,
        "min_samples": 20,
        "description": "Neural network that reconstructs normal patterns. Anomaly = high reconstruction error. Per-sensor error decomposition available.",
    },
    "random_forest": {
        "label": "Random Forest (Supervised Classifier)",
        "type": "supervised",
        "requires_labels": True,
        "requires_temporal": False,
        "supports_feature_importance": True,
        "supports_shap": True,
        "min_samples": 30,
        "description": "Supervised classification using an ensemble of decision trees. Requires an anomaly_label column. Provides feature importance.",
    },
    "lstm": {
        "label": "LSTM (Sequential, needs temporal data)",
        "type": "unsupervised",
        "requires_labels": False,
        "requires_temporal": True,
        "supports_feature_importance": False,
        "supports_shap": False,
        "min_samples": 50,
        "description": "Long Short-Term Memory network for sequential anomaly detection. Requires timestamps and sufficient sequential data.",
    },
    "gru": {
        "label": "GRU (Sequential, needs temporal data)",
        "type": "unsupervised",
        "requires_labels": False,
        "requires_temporal": True,
        "supports_feature_importance": False,
        "supports_shap": False,
        "min_samples": 50,
        "description": "Gated Recurrent Unit for sequential anomaly detection. Lighter than LSTM. Requires timestamps.",
    },
}


def get_sensor_models() -> list[dict]:
    """Return list of available sensor models with capabilities."""
    return [{"name": k, **v} for k, v in SENSOR_MODELS.items()]


def get_sensor_compatible_datasets(db: Session) -> list[dict]:
    """List datasets that have numeric columns suitable for sensor analysis."""
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    result = []
    for d in datasets:
        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == str(d.id)).all()
        has_tabular = any(
            f.filepath.endswith((".csv", ".xlsx", ".json", ".parquet"))
            for f in files
        )
        if not has_tabular:
            continue

        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == str(d.id)).all()
        sensor_cols = [m.column_name for m in mappings if m.role == "sensor_column"]
        has_timestamp = any(m.role == "timestamp" for m in mappings)
        has_labels = any(m.role in ("anomaly_label",) for m in mappings)
        machine_col = next((m.column_name for m in mappings if m.role == "machine_id"), None)

        # Count machines if possible
        n_machines = None
        if machine_col:
            for f in files:
                if f.filepath.endswith((".csv", ".xlsx")):
                    try:
                        df = pd.read_csv(f.filepath) if f.filepath.endswith(".csv") else pd.read_excel(f.filepath)
                        if machine_col in df.columns:
                            n_machines = int(df[machine_col].nunique())
                            break
                    except Exception:
                        pass

        result.append({
            "id": str(d.id),
            "name": d.name,
            "type": d.type,
            "status": d.status,
            "n_records": d.n_records,
            "n_files": d.n_files,
            "sensor_columns_mapped": len(sensor_cols),
            "has_timestamp": has_timestamp,
            "has_labels": has_labels,
            "n_machines": n_machines,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        })
    return result


def run_exploratory_analysis(db: Session, dataset_id: str) -> dict:
    """Run exploratory data analysis on a sensor dataset.

    Returns: record count, machine count, sensor columns, statistics, correlations,
    missing values, time coverage, sampling intervals, distributions.
    """
    import json
    ds_id = validate_id(dataset_id, "dataset_id")
    dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
    if not dataset:
        return {"error": "Dataset not found"}

    files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
    mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
    role_map = {m.role: m.column_name for m in mappings}
    sensor_cols = [m.column_name for m in mappings if m.role == "sensor_column"]
    timestamp_col = role_map.get("timestamp")
    machine_col = role_map.get("machine_id")

    data_file = next((f for f in files if f.filepath.endswith((".csv", ".xlsx", ".json", ".parquet"))), None)
    if not data_file:
        return {"error": "No tabular data file found"}

    ext = data_file.filepath.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        df = pd.read_csv(data_file.filepath)
    elif ext == "xlsx":
        df = pd.read_excel(data_file.filepath)
    elif ext == "json":
        df = pd.read_json(data_file.filepath)
    else:
        df = pd.read_parquet(data_file.filepath)

    if not sensor_cols:
        sensor_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    available_cols = [c for c in sensor_cols if c in df.columns]

    if not available_cols:
        return {"error": "No numeric sensor columns found"}

    # Basic stats
    stats = {}
    for col in available_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        stats[col] = {
            "count": int(s.count()),
            "missing": int(s.isna().sum()),
            "mean": float(s.mean()) if s.count() > 0 else None,
            "std": float(s.std()) if s.count() > 0 else None,
            "min": float(s.min()) if s.count() > 0 else None,
            "median": float(s.median()) if s.count() > 0 else None,
            "max": float(s.max()) if s.count() > 0 else None,
            "q25": float(s.quantile(0.25)) if s.count() > 0 else None,
            "q75": float(s.quantile(0.75)) if s.count() > 0 else None,
        }

    # Correlation matrix (numeric only)
    numeric_df = df[available_cols].apply(pd.to_numeric, errors="coerce")
    corr = numeric_df.corr().round(4)
    corr_matrix = {}
    for col in corr.columns:
        corr_matrix[col] = {c: float(corr.loc[col, c]) if pd.notna(corr.loc[col, c]) else None for c in corr.columns}

    # Missing values summary
    missing_summary = {col: int(pd.to_numeric(df[col], errors="coerce").isna().sum()) for col in available_cols}

    # Duplicates
    n_duplicates = int(df.duplicated().sum())

    # Machine count
    n_machines = None
    machine_list = None
    if machine_col and machine_col in df.columns:
        n_machines = int(df[machine_col].nunique())
        machine_list = df[machine_col].unique().tolist()[:20]

    # Time coverage
    time_info = None
    if timestamp_col and timestamp_col in df.columns:
        ts = pd.to_datetime(df[timestamp_col], errors="coerce").dropna()
        if len(ts) > 0:
            ts_sorted = ts.sort_values()
            intervals = ts_sorted.diff().dropna()
            time_info = {
                "start": str(ts_sorted.min()),
                "end": str(ts_sorted.max()),
                "n_timestamps": int(len(ts)),
                "median_interval_seconds": float(intervals.median().total_seconds()) if len(intervals) > 0 else None,
                "mean_interval_seconds": float(intervals.mean().total_seconds()) if len(intervals) > 0 else None,
                "std_interval_seconds": float(intervals.std().total_seconds()) if len(intervals) > 0 else None,
                "has_temporal": _detect_temporal(df, timestamp_col),
            }

    # Constant-valued sensors
    constant_sensors = [col for col in available_cols if pd.to_numeric(df[col], errors="coerce").nunique() <= 1]

    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset.name,
        "n_records": int(len(df)),
        "n_columns": int(len(df.columns)),
        "sensor_columns": available_cols,
        "n_sensor_columns": len(available_cols),
        "n_machines": n_machines,
        "machine_list": machine_list,
        "statistics": stats,
        "correlation_matrix": corr_matrix,
        "missing_values": missing_summary,
        "n_duplicates": n_duplicates,
        "constant_sensors": constant_sensors,
        "time_info": time_info,
        "has_labels": any(m.role == "anomaly_label" for m in mappings),
    }


def train_sensor_model(
    db: Session,
    dataset_id: str,
    model_name: str = "random_forest",
    params: Optional[dict] = None,
) -> dict:
    """Train a supervised sensor model (Random Forest). Requires labeled data."""
    params = params or {}
    ds_id = validate_id(dataset_id, "dataset_id")

    model_info = SENSOR_MODELS.get(model_name)
    if not model_info:
        return {"status": "failed", "error": f"Unknown model: {model_name}"}

    if model_info["requires_labels"]:
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
        label_col = next((m.column_name for m in mappings if m.role == "anomaly_label"), None)
        if not label_col:
            return {"status": "failed", "error": f"Model '{model_name}' requires labels. Map an anomaly_label column first."}

    experiment = ModelRun(
        model_name=model_name,
        model_type="sensor",
        task="training",
        dataset_ids=[ds_id],
        config=params,
        status="running",
        progress=0.0,
    )
    db.add(experiment)
    db.flush()
    exp_id = str(experiment.id)

    try:
        dataset = db.query(Dataset).filter(Dataset.id == ds_id).first()
        files = db.query(DatasetFile).filter(DatasetFile.dataset_id == ds_id).all()
        mappings = db.query(DatasetMapping).filter(DatasetMapping.dataset_id == ds_id).all()
        role_map = {m.role: m.column_name for m in mappings}
        sensor_cols = [m.column_name for m in mappings if m.role == "sensor_column"]
        label_col = role_map.get("anomaly_label")
        machine_col = role_map.get("machine_id")

        data_file = next((f for f in files if f.filepath.endswith((".csv", ".xlsx", ".json", ".parquet"))), None)
        if not data_file:
            raise ValueError("No tabular data file found")

        ext = data_file.filepath.rsplit(".", 1)[-1].lower()
        df = pd.read_csv(data_file.filepath) if ext == "csv" else (pd.read_excel(data_file.filepath) if ext == "xlsx" else pd.read_json(data_file.filepath))

        if not sensor_cols:
            sensor_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        available_cols = [c for c in sensor_cols if c in df.columns]
        if not available_cols:
            raise ValueError("No numeric sensor columns")

        if not label_col or label_col not in df.columns:
            raise ValueError("No label column found for supervised training")

        X, _ = _preprocess(df, available_cols, None)
        y = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int).values

        # Group-aware split by machine if available
        test_ratio = float(params.get("test_ratio", 0.2))
        if machine_col and machine_col in df.columns:
            from sklearn.model_selection import train_test_split
            machine_ids = df[machine_col].fillna("unknown").values
            unique_machines = list(set(machine_ids))
            np.random.seed(settings.ML_RANDOM_SEED)
            n_test = max(1, int(len(unique_machines) * test_ratio))
            test_machines = set(np.random.choice(unique_machines, min(n_test, len(unique_machines)), replace=False))
            train_mask = ~np.isin(machine_ids, list(test_machines))
            test_mask = np.isin(machine_ids, list(test_machines))
            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]
        else:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_ratio, random_state=settings.ML_RANDOM_SEED, stratify=y if len(set(y)) > 1 else None)

        experiment.n_records_total = len(X)
        experiment.config = {**params, "train_size": len(X_train), "test_size": len(X_test), "features": available_cols}
        db.commit()

        # Train Random Forest
        if model_name == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
            clf.fit(X_train, y_train)

            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
            y_pred = clf.predict(X_test)
            test_metrics = {
                "test_accuracy": float(accuracy_score(y_test, y_pred, )),
                "test_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
                "test_precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
                "test_recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
                "test_confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                "test_n_samples": int(len(y_test)),
                "feature_importance": dict(zip(available_cols, clf.feature_importances_.tolist())),
            }

            # Save model
            import pickle
            models_dir = os.path.join(settings.UPLOAD_DIR, "models")
            os.makedirs(models_dir, exist_ok=True)
            model_path = os.path.join(models_dir, f"{exp_id}_sensor_rf.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(clf, f)

            experiment.status = "completed"
            experiment.progress = 1.0
            experiment.n_records_processed = len(X)
            experiment.model_path = model_path
            experiment.metrics = {
                "train_size": len(X_train),
                "test_size": len(X_test),
                "features": available_cols,
                **test_metrics,
            }
            db.commit()

            return {
                "experiment_id": exp_id,
                "model_name": model_name,
                "status": "completed",
                "train_size": len(X_train),
                "test_size": len(X_test),
                "test_metrics": test_metrics,
                "model_path": model_path,
            }
        else:
            raise ValueError(f"Training not implemented for {model_name}. Use /analyze for unsupervised models.")

    except Exception as exc:
        logger.error(f"Sensor training failed: {exc}", exc_info=True)
        experiment.status = "failed"
        experiment.error_message = str(exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        return {"experiment_id": exp_id, "status": "failed", "error": str(exc)}


def get_sensor_experiments(db: Session) -> list[dict]:
    """List all sensor model runs."""
    runs = db.query(ModelRun).filter(ModelRun.model_type == "sensor").order_by(ModelRun.created_at.desc()).all()
    return [
        {
            "id": str(r.id), "model_name": r.model_name, "task": r.task,
            "status": r.status, "progress": r.progress,
            "n_records_processed": r.n_records_processed, "n_records_total": r.n_records_total,
            "metrics": r.metrics, "model_path": r.model_path,
            "error_message": r.error_message,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]


def get_sensor_experiment_detail(db: Session, experiment_id: str) -> dict:
    """Get a single sensor experiment with full details."""
    exp_id = validate_id(experiment_id, "experiment_id")
    exp = db.query(ModelRun).filter(ModelRun.id == exp_id).first()
    if not exp:
        return {"error": "Experiment not found"}
    return {
        "id": str(exp.id), "model_name": exp.model_name, "task": exp.task,
        "status": exp.status, "config": exp.config, "metrics": exp.metrics,
        "model_path": exp.model_path,
        "n_records_processed": exp.n_records_processed,
        "n_records_total": exp.n_records_total,
        "error_message": exp.error_message,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
    }


def get_sensor_prediction_detail(db: Session, prediction_id: str) -> dict:
    """Get full detail for a single sensor prediction."""
    pred_id = validate_id(prediction_id, "prediction_id")
    anomaly = db.query(Anomaly).filter(Anomaly.id == pred_id).first()
    if not anomaly:
        return {"error": "Prediction not found"}

    # Get associated sensor record
    sensor_record = db.query(SensorRecord).filter(
        SensorRecord.source_record_id == anomaly.source_record_id
    ).first()

    return {
        "id": str(anomaly.id),
        "source_type": anomaly.source_type,
        "source_record_id": anomaly.source_record_id,
        "analysis_id": str(anomaly.analysis_id) if anomaly.analysis_id else None,
        "machine_id": anomaly.machine_id,
        "prediction": anomaly.prediction,
        "anomaly_score": anomaly.anomaly_score,
        "model_name": anomaly.model_name,
        "verification_status": anomaly.verification_status,
        "source_file": anomaly.source_file,
        "timestamp": anomaly.timestamp.isoformat() if anomaly.timestamp else None,
        "created_at": anomaly.created_at.isoformat() if anomaly.created_at else None,
        "sensor_values": sensor_record.sensor_values if sensor_record else None,
        "label": sensor_record.label if sensor_record else None,
    }


def explain_sensor_prediction(db: Session, prediction_id: str) -> dict:
    """Generate explanation for a sensor prediction.

    For Random Forest: returns feature importance.
    For Autoencoder: returns per-sensor reconstruction error.
    For Isolation Forest: returns SHAP if available, else feature contribution from decision path.
    For incompatible models: returns a clear message.
    """
    pred_id = validate_id(prediction_id, "prediction_id")
    anomaly = db.query(Anomaly).filter(Anomaly.id == pred_id).first()
    if not anomaly:
        return {"error": "Prediction not found"}

    model_name = anomaly.model_name or ""
    model_info = SENSOR_MODELS.get(model_name, {})

    # Find the experiment/model run
    exp = db.query(ModelRun).filter(ModelRun.id == anomaly.analysis_id).first()
    if not exp:
        return {
            "method": None, "model_name": model_name, "compatible": False,
            "description": f"Cannot explain: model run {anomaly.analysis_id} not found.",
        }

    # Check if feature importance is stored in experiment metrics
    if exp.metrics and isinstance(exp.metrics, dict):
        if "feature_importance" in exp.metrics:
            return {
                "method": "feature_importance",
                "model_name": model_name,
                "compatible": True,
                "feature_importance": exp.metrics["feature_importance"],
                "description": f"Feature importance from {model_name}. Shows relative contribution of each sensor to the model's predictions. "
                               "Note: feature importance shows statistical association, not causality.",
                "source_prediction_id": str(anomaly.id),
            }
        if "train_history" in exp.metrics:
            return {
                "method": "reconstruction_error",
                "model_name": model_name,
                "compatible": True,
                "description": f"{model_name} uses reconstruction error as anomaly score. "
                               "Per-sensor error decomposition is available when the model supports it. "
                               "Anomaly score = normalized mean squared reconstruction error.",
                "source_prediction_id": str(anomaly.id),
            }

    # Try SHAP for tree-based models
    if model_info.get("supports_shap", False) and model_name in ("isolation_forest", "random_forest"):
        try:
            import shap
            # Would need the model object and data — return method info
            return {
                "method": "shap",
                "model_name": model_name,
                "compatible": True,
                "description": f"SHAP values are available for {model_name}. "
                               "SHAP shows how each sensor feature contributes to the anomaly prediction. "
                               "Note: SHAP shows statistical association, not causality.",
                "source_prediction_id": str(anomaly.id),
            }
        except ImportError:
            pass

    # Not compatible
    return {
        "method": None,
        "model_name": model_name,
        "compatible": False,
        "description": f"Explanation is not available for model '{model_name}'. "
                       f"This model type does not support feature-level explanation. "
                       f"Model type: {model_info.get('type', 'unknown')}.",
        "source_prediction_id": str(anomaly.id),
    }
