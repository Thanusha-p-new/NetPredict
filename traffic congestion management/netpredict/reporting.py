"""CSV telemetry logging, prediction log persistence, alert extraction, and report exports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from netpredict.config import (
    DATASET_PATH,
    PREDICTION_HISTORY_PATH,
    TELEMETRY_HISTORY_PATH,
)


def load_historical_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the primary historical network traffic CSV dataset, generating it if missing."""
    if not path.exists():
        from netpredict.data_generator import save_datasets

        save_datasets(dataset_path=path)
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def append_telemetry_record(
    record: dict[str, Any],
    path: Path = TELEMETRY_HISTORY_PATH,
) -> None:
    """Append a single live/simulated/manual telemetry record to CSV storage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([record])
    write_header = not path.exists()
    row_df.to_csv(path, mode="a", header=write_header, index=False)


def load_telemetry_history(path: Path = TELEMETRY_HISTORY_PATH) -> pd.DataFrame:
    """Load user-recorded telemetry history CSV."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def append_prediction_records(
    pred_df: pd.DataFrame,
    input_source: str,
    path: Path = PREDICTION_HISTORY_PATH,
) -> None:
    """Persist prediction results to CSV for Analytics & Reports."""
    if pred_df is None or pred_df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    to_save = pred_df.copy()
    to_save.insert(0, "logged_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    to_save.insert(1, "input_source", input_source)
    write_header = not path.exists()
    to_save.to_csv(path, mode="a", header=write_header, index=False)


def load_prediction_history(path: Path = PREDICTION_HISTORY_PATH) -> pd.DataFrame:
    """Load persisted prediction logs."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def extract_congestion_events(df: pd.DataFrame, max_events: int = 100) -> pd.DataFrame:
    """Extract Moderate and High Risk congestion events from historical telemetry."""
    if df is None or df.empty:
        return pd.DataFrame()

    status_col = "target_congestion_5m" if "target_congestion_5m" in df.columns else "current_congestion_state"
    if status_col not in df.columns:
        return pd.DataFrame()

    events = df[df[status_col].isin(["Moderate Risk", "High Risk"])].copy()
    if events.empty:
        return events

    events = events.sort_values("timestamp", ascending=False).head(max_events)
    cols = [
        c
        for c in [
            "timestamp",
            "traffic_regime",
            "bandwidth_mbps",
            "throughput_mbps",
            "utilization_pct",
            "latency_ms",
            "packet_loss_pct",
            "jitter_ms",
            "current_congestion_state",
            "target_congestion_5m",
        ]
        if c in events.columns
    ]
    return events[cols].reset_index(drop=True)
