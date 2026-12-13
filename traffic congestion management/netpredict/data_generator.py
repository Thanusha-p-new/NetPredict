"""Reproducible synthetic time-series network traffic dataset generator for NetPredict."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from netpredict.config import (
    DATASET_PATH,
    PREDICTION_HORIZON_MINUTES,
    SAMPLE_UPLOAD_PATH,
)


def _compute_congestion_label(
    utilization: float,
    latency: float,
    packet_loss: float,
    jitter: float,
) -> str:
    """Determine ground-truth congestion state from multi-metric network health."""
    stress_score = (
        0.45 * max(0.0, (utilization - 50.0) / 50.0)
        + 0.25 * max(0.0, (latency - 25.0) / 120.0)
        + 0.20 * max(0.0, packet_loss / 4.0)
        + 0.10 * max(0.0, (jitter - 5.0) / 35.0)
    )

    if utilization >= 83.0 or packet_loss >= 2.2 or latency >= 95.0 or stress_score >= 0.58:
        return "High Risk"
    if utilization >= 66.0 or packet_loss >= 0.75 or latency >= 48.0 or stress_score >= 0.30:
        return "Moderate Risk"
    return "Normal"


def generate_network_dataset(
    n_minutes: int = 14400,
    seed: int = 42,
    start_time: datetime | None = None,
) -> pd.DataFrame:
    """
    Generate a realistic 1-minute resolution network telemetry time series (default: 10 days).

    Includes diurnal enterprise traffic cycles, gradual ramp-ups, transient bursts,
    degraded-link capacity drops, and recovery periods distributed across all days so
    chronological train/calibration/test splits all contain balanced traffic regimes.
    Targets represent the actual network congestion state 5 minutes in the future (t + 5 min).
    """
    rng = np.random.default_rng(seed)
    if start_time is None:
        start_time = datetime(2026, 12, 1, 0, 0, 0)

    total_rows = n_minutes + PREDICTION_HORIZON_MINUTES
    timestamps = [start_time + timedelta(minutes=i) for i in range(total_rows)]

    # Base diurnal traffic demand curve (in Mbps) on a nominal 1000 Mbps link
    hours = np.array([(ts.hour + ts.minute / 60.0) for ts in timestamps])
    weekdays = np.array([ts.weekday() for ts in timestamps])

    # Business hours peak around 11:30 and 16:00; moderate evening load
    diurnal = (
        280.0
        + 430.0 * np.exp(-0.5 * ((hours - 11.5) / 3.0) ** 2)
        + 390.0 * np.exp(-0.5 * ((hours - 16.0) / 2.6) ** 2)
    )
    weekend_factor = np.where(weekdays >= 5, 0.86, 1.0)
    demand = diurnal * weekend_factor

    # Autoregressive correlated load fluctuations (AR(1) process)
    ar_noise = np.zeros(total_rows)
    for t in range(1, total_rows):
        ar_noise[t] = 0.90 * ar_noise[t - 1] + rng.normal(0.0, 26.0)

    demand = demand + ar_noise

    # Inject structured traffic regimes evenly across time blocks
    bandwidth = np.full(total_rows, 1000.0)
    regime_labels = np.array(["Baseline"] * total_rows, dtype=object)

    block_size = 720  # 12-hour blocks
    for blk_start in range(30, total_rows - 140, block_size):
        # 1. Sustained congestion ramp-up in each 12-hour block
        ramp_start = blk_start + int(rng.integers(20, 220))
        dur = int(rng.integers(30, 60))
        peak_add = float(rng.uniform(280.0, 520.0))
        envelope = np.sin(np.linspace(0.0, np.pi, dur)) ** 1.15
        demand[ramp_start : ramp_start + dur] += peak_add * envelope
        regime_labels[ramp_start : ramp_start + dur] = "Peak Surge"

        # 2. High-rate packet burst in each 12-hour block
        burst_start = blk_start + int(rng.integers(280, 460))
        b_dur = int(rng.integers(10, 22))
        demand[burst_start : burst_start + b_dur] += float(rng.uniform(220.0, 420.0))
        regime_labels[burst_start : burst_start + b_dur] = "Traffic Burst"

        # 3. Degraded link / failover event in alternating blocks
        if (blk_start // block_size) % 2 == 0:
            deg_start = blk_start + int(rng.integers(480, 580))
            d_dur = int(rng.integers(30, 55))
            bandwidth[deg_start : deg_start + d_dur] = float(rng.choice([500.0, 600.0, 700.0]))
            regime_labels[deg_start : deg_start + d_dur] = "Degraded Link"

    burst_packet_factor = np.where(regime_labels == "Traffic Burst", 1.55, 1.0)

    # Physical clipping: throughput cannot exceed available link bandwidth
    raw_demand = np.clip(demand + rng.normal(0.0, 10.0, size=total_rows), 55.0, 1450.0)
    throughput = np.minimum(raw_demand, bandwidth * 0.996)
    utilization = np.clip((throughput / bandwidth) * 100.0, 1.0, 99.6)

    # Queueing-based latency, jitter, packet loss, and packet rate
    rho = np.clip(utilization / 100.0, 0.01, 0.995)
    base_rtt = 12.5 + rng.normal(0.0, 1.0, size=total_rows)
    queue_delay = 14.0 * (rho / (1.0 - 0.93 * rho))
    overflow_penalty = np.where(raw_demand > bandwidth, (raw_demand - bandwidth) * 0.12, 0.0)
    latency = np.clip(base_rtt + queue_delay + overflow_penalty + rng.normal(0.0, 2.0, size=total_rows), 3.0, 480.0)

    # Jitter correlates with queue occupancy and short-term utilization delta
    util_diff = np.abs(np.diff(utilization, prepend=utilization[0]))
    jitter = np.clip(
        1.2 + 0.14 * queue_delay + 0.45 * util_diff + rng.exponential(1.0, size=total_rows),
        0.2,
        95.0,
    )

    # Packet loss follows RED-style tail drop above ~65% utilization + demand overflow
    excess_util = np.maximum(utilization - 65.0, 0.0)
    red_drop = np.where(utilization > 65.0, (excess_util / 35.0) ** 2.1 * 4.8, 0.02)
    overflow_drop = np.where(raw_demand > bandwidth, ((raw_demand - bandwidth) / bandwidth) * 8.5, 0.0)
    packet_loss = np.clip(
        red_drop + overflow_drop + rng.normal(0.0, 0.10, size=total_rows),
        0.0,
        18.0,
    )

    # Packet rate (pps): assuming avg packet size ~ 700-1150 bytes depending on burst regime
    avg_pkt_bytes = rng.uniform(760.0, 1080.0, size=total_rows) / burst_packet_factor
    packet_rate = np.clip((throughput * 1_000_000.0) / (avg_pkt_bytes * 8.0), 500.0, 350000.0)

    current_status = [
        _compute_congestion_label(utilization[i], latency[i], packet_loss[i], jitter[i])
        for i in range(total_rows)
    ]

    df = pd.DataFrame(
        {
            "timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
            "bandwidth_mbps": np.round(bandwidth, 2),
            "throughput_mbps": np.round(throughput, 2),
            "utilization_pct": np.round(utilization, 2),
            "latency_ms": np.round(latency, 2),
            "packet_loss_pct": np.round(packet_loss, 3),
            "jitter_ms": np.round(jitter, 2),
            "packet_rate_pps": np.round(packet_rate, 0).astype(int),
            "traffic_regime": regime_labels,
            "current_congestion_state": current_status,
        }
    )

    # Target label is the future state exactly 5 minutes ahead (t + 5)
    df["target_congestion_5m"] = df["current_congestion_state"].shift(-PREDICTION_HORIZON_MINUTES)

    # Drop the trailing 5 rows that lack a 5-minute future horizon
    df = df.iloc[:-PREDICTION_HORIZON_MINUTES].reset_index(drop=True)
    return df


def save_datasets(
    dataset_path: Path = DATASET_PATH,
    sample_upload_path: Path = SAMPLE_UPLOAD_PATH,
) -> tuple[Path, Path]:
    """Generate and persist the full training/historical dataset and a sample CSV for uploads."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_network_dataset()
    df.to_csv(dataset_path, index=False)

    # Sample upload CSV: 60 representative recent rows without the target label
    sample_slice = df.iloc[1400:1460][
        [
            "timestamp",
            "bandwidth_mbps",
            "throughput_mbps",
            "utilization_pct",
            "latency_ms",
            "packet_loss_pct",
            "jitter_ms",
            "packet_rate_pps",
        ]
    ].copy()
    sample_slice.to_csv(sample_upload_path, index=False)
    return dataset_path, sample_upload_path
