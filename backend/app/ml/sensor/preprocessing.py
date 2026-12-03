"""Sensor data preprocessing: loading, cleaning, scaling, temporal detection, sliding windows."""

import pandas as pd
import numpy as np
from typing import Optional, tuple
import logging

logger = logging.getLogger("industrial_ai.sensor")


def load_sensor_data(filepath: str, mappings: dict) -> pd.DataFrame:
    """Load sensor data from file using column mappings.

    Args:
        filepath: path to the data file
        mappings: dict of role -> column_name (from dataset_mappings)

    Returns:
        DataFrame with mapped columns
    """
    ext = filepath.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        df = pd.read_csv(filepath)
    elif ext == "xlsx":
        df = pd.read_excel(filepath)
    elif ext == "json":
        df = pd.read_json(filepath)
    elif ext == "parquet":
        df = pd.read_parquet(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return df


def detect_temporal_structure(df: pd.DataFrame, timestamp_col: Optional[str]) -> dict:
    """Detect if the data has meaningful temporal structure.

    Returns:
        dict with 'has_temporal' (bool), 'n_records', 'time_range', 'interval_stats'
    """
    if timestamp_col is None or timestamp_col not in df.columns:
        return {"has_temporal": False, "n_records": len(df)}

    ts = pd.to_datetime(df[timestamp_col], errors="coerce")
    valid_ts = ts.dropna()

    if len(valid_ts) < 10:
        return {"has_temporal": False, "n_records": len(df), "message": "Too few valid timestamps"}

    # Sort by timestamp
    df_sorted = df.loc[valid_ts.index].sort_values(timestamp_col)
    valid_ts = valid_ts.loc[df_sorted.index]

    intervals = valid_ts.diff().dropna()
    mean_interval = intervals.mean()
    std_interval = intervals.std()

    # Temporal structure exists if intervals are roughly regular
    has_temporal = std_interval < mean_interval * 2 if mean_interval and std_interval else False

    return {
        "has_temporal": has_temporal,
        "n_records": len(df),
        "time_range": {"start": str(valid_ts.min()), "end": str(valid_ts.max())},
        "interval_stats": {
            "mean_seconds": mean_interval.total_seconds() if mean_interval else None,
            "std_seconds": std_interval.total_seconds() if std_interval else None,
        },
    }


def preprocess_sensor_data(
    df: pd.DataFrame,
    sensor_columns: list[str],
    timestamp_col: Optional[str] = None,
    handle_missing: str = "interpolate",
) -> tuple[np.ndarray, Optional[pd.Series]]:
    """Preprocess sensor data for anomaly detection.

    Args:
        df: raw DataFrame
        sensor_columns: list of numerical sensor column names
        timestamp_col: timestamp column name (optional)
        handle_missing: "interpolate", "drop", or "fill_mean"

    Returns:
        X: (n_samples, n_features) numpy array of scaled sensor values
        timestamps: pandas Series of timestamps (or None)
    """
    # Select sensor columns
    available_cols = [c for c in sensor_columns if c in df.columns]
    if not available_cols:
        raise ValueError("No valid sensor columns found in data")

    data = df[available_cols].copy()

    # Handle missing values
    if handle_missing == "interpolate":
        data = data.interpolate(method="linear", limit_direction="both")
        data = data.fillna(data.mean())  # fill any remaining NaNs
    elif handle_missing == "drop":
        data = data.dropna()
    elif handle_missing == "fill_mean":
        data = data.fillna(data.mean())

    # Convert to numpy
    X = data.values.astype(float)

    # Get timestamps
    timestamps = None
    if timestamp_col and timestamp_col in df.columns:
        timestamps = pd.to_datetime(df[timestamp_col], errors="coerce")

    return X, timestamps


def create_sliding_windows(
    data: np.ndarray, window_size: int = 10, stride: int = 1
) -> np.ndarray:
    """Create sliding windows for sequential models (LSTM, GRU).

    Args:
        data: (n_samples, n_features) array
        window_size: number of time steps per window
        stride: step between windows

    Returns:
        windows: (n_windows, window_size, n_features) array
    """
    n_samples, n_features = data.shape
    n_windows = max(0, (n_samples - window_size) // stride + 1)
    windows = np.zeros((n_windows, window_size, n_features))

    for i in range(n_windows):
        start = i * stride
        end = start + window_size
        windows[i] = data[start:end]

    return windows
