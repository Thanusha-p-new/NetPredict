"""Central configuration, constants, schemas, and NOC styling palette for NetPredict."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATASET_PATH = DATA_DIR / "network_traffic_dataset.csv"
SAMPLE_UPLOAD_PATH = DATA_DIR / "sample_upload.csv"
TELEMETRY_HISTORY_PATH = DATA_DIR / "telemetry_history.csv"
PREDICTION_HISTORY_PATH = DATA_DIR / "prediction_history.csv"

MODEL_PATH = MODELS_DIR / "congestion_rf_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

PREDICTION_HORIZON_MINUTES = 5

CORE_FEATURES = [
    "bandwidth_mbps",
    "throughput_mbps",
    "utilization_pct",
    "latency_ms",
    "packet_loss_pct",
    "jitter_ms",
    "packet_rate_pps",
]

ENGINEERED_FEATURES = [
    "utilization_delta_5m",
    "latency_delta_5m",
    "utilization_rolling_mean_5m",
    "throughput_to_bandwidth_ratio",
    "loss_latency_interaction",
]

ALL_CANDIDATE_FEATURES = CORE_FEATURES + ENGINEERED_FEATURES

FEATURE_DISPLAY_NAMES = {
    "bandwidth_mbps": "Available Network Capacity (Bandwidth) (Mbps)",
    "throughput_mbps": "Actual Data Transfer Speed (Throughput) (Mbps)",
    "utilization_pct": "Network Usage (%)",
    "latency_ms": "Response Time (Latency) (ms)",
    "packet_loss_pct": "Lost Data Packets (Packet Loss) (%)",
    "jitter_ms": "Delay Variation (Jitter) (ms)",
    "packet_rate_pps": "Packets Transferred Per Second (packets/sec)",
    "utilization_delta_5m": "5-Min Network Usage Trend (%)",
    "latency_delta_5m": "5-Min Response Time Trend (ms)",
    "utilization_rolling_mean_5m": "5-Min Avg Network Usage (%)",
    "throughput_to_bandwidth_ratio": "Data Transfer / Capacity Ratio",
    "loss_latency_interaction": "Lost Packets x Response Time Index",
}

FEATURE_BOUNDS = {
    "bandwidth_mbps": (1.0, 100000.0),
    "throughput_mbps": (0.0, 100000.0),
    "utilization_pct": (0.0, 100.0),
    "latency_ms": (0.1, 5000.0),
    "packet_loss_pct": (0.0, 100.0),
    "jitter_ms": (0.0, 2000.0),
    "packet_rate_pps": (0.0, 2000000.0),
}

# Healthy baseline reference values used for per-sample deviation explainability
HEALTHY_BASELINES = {
    "bandwidth_mbps": 1000.0,
    "throughput_mbps": 320.0,
    "utilization_pct": 32.0,
    "latency_ms": 18.0,
    "packet_loss_pct": 0.15,
    "jitter_ms": 3.0,
    "packet_rate_pps": 28000.0,
    "utilization_delta_5m": 0.0,
    "latency_delta_5m": 0.0,
    "utilization_rolling_mean_5m": 32.0,
    "throughput_to_bandwidth_ratio": 0.32,
    "loss_latency_interaction": 2.7,
}

CLASS_LABELS = ["Normal", "Moderate Risk", "High Risk"]
CLASS_TO_INT = {label: idx for idx, label in enumerate(CLASS_LABELS)}
INT_TO_CLASS = {idx: label for idx, label in enumerate(CLASS_LABELS)}

# NOC color tokens
NOC_COLORS = {
    "bg_primary": "#0A0F1C",
    "bg_secondary": "#111827",
    "bg_card": "#151E30",
    "border": "#24324D",
    "text_primary": "#E5EDF8",
    "text_secondary": "#94A3B8",
    "accent_teal": "#00D4AA",
    "accent_cyan": "#00B4D8",
    "accent_blue": "#3B82F6",
    "status_normal": "#10B981",
    "status_moderate": "#F59E0B",
    "status_high": "#EF4444",
}

RISK_COLORS = {
    "Normal": "#10B981",
    "Moderate Risk": "#F59E0B",
    "High Risk": "#EF4444",
}
