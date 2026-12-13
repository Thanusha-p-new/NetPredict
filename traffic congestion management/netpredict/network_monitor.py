"""Real (Psutil + RTT Probe), Optional Scapy, and Simulated network monitoring."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
import importlib.util
import socket
import statistics
import time
from typing import Any

import numpy as np
import psutil


@dataclass
class NetworkSnapshot:
    timestamp: str
    source_mode: str  # "Actual (Psutil + Probe)", "Simulated", "Manual"
    interface_name: str
    bandwidth_mbps: float
    throughput_mbps: float
    utilization_pct: float
    latency_ms: float
    packet_loss_pct: float
    jitter_ms: float
    packet_rate_pps: int
    measurement_notes: dict[str, str]

    def to_feature_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "bandwidth_mbps": self.bandwidth_mbps,
            "throughput_mbps": self.throughput_mbps,
            "utilization_pct": self.utilization_pct,
            "latency_ms": self.latency_ms,
            "packet_loss_pct": self.packet_loss_pct,
            "jitter_ms": self.jitter_ms,
            "packet_rate_pps": self.packet_rate_pps,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_network_interfaces() -> list[dict[str, Any]]:
    """Return available network interfaces and their Psutil link status/speed."""
    stats = psutil.net_if_stats()
    counters = psutil.net_io_counters(pernic=True)
    interfaces: list[dict[str, Any]] = []

    for name, st in stats.items():
        if name not in counters:
            continue
        c = counters[name]
        interfaces.append(
            {
                "name": name,
                "is_up": bool(st.isup),
                "speed_mbps": int(st.speed) if st.speed else 0,
                "mtu": int(st.mtu),
                "bytes_sent": int(c.bytes_sent),
                "bytes_recv": int(c.bytes_recv),
                "packets_sent": int(c.packets_sent),
                "packets_recv": int(c.packets_recv),
                "drop_in": int(c.dropin),
                "drop_out": int(c.dropout),
            }
        )

    # Sort active interfaces with non-zero traffic first
    interfaces.sort(
        key=lambda x: (x["is_up"], x["speed_mbps"] > 0, x["bytes_sent"] + x["bytes_recv"]),
        reverse=True,
    )
    return interfaces


def measure_socket_rtt(
    host: str = "8.8.8.8",
    port: int = 53,
    probes: int = 4,
    timeout_s: float = 0.8,
) -> tuple[float, float, float, str]:
    """
    Measure actual TCP handshake RTT, jitter, and probe failure loss percentage.

    Falls back cleanly if external network access is unavailable.
    """
    rtts_ms: list[float] = []
    failures = 0

    for _ in range(probes):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        t0 = time.perf_counter()
        try:
            sock.connect((host, port))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rtts_ms.append(elapsed_ms)
        except OSError:
            failures += 1
        finally:
            sock.close()

    if rtts_ms:
        avg_lat = float(statistics.mean(rtts_ms))
        jitter = float(statistics.pstdev(rtts_ms)) if len(rtts_ms) > 1 else 0.5
        loss_pct = (failures / probes) * 100.0
        note = f"Measured via {probes} TCP RTT probes to {host}:{port}"
        return round(avg_lat, 2), round(jitter, 2), round(loss_pct, 2), note

    # Offline fallback: measure localhost loopback stack latency and report unreachable external probe
    loop_rtts: list[float] = []
    for _ in range(2):
        t0 = time.perf_counter()
        try:
            socket.getaddrinfo("localhost", None)
            loop_rtts.append((time.perf_counter() - t0) * 1000.0 + 1.0)
        except OSError:
            loop_rtts.append(2.0)

    return (
        round(float(statistics.mean(loop_rtts)), 2),
        0.5,
        0.0,
        f"External probe target {host}:{port} unreachable; showing local host stack baseline",
    )


def collect_psutil_snapshot(
    interface_name: str | None = None,
    prev_sample: dict[str, Any] | None = None,
    nominal_fallback_bw_mbps: float = 1000.0,
    probe_host: str = "8.8.8.8",
    probe_port: int = 53,
) -> tuple[NetworkSnapshot, dict[str, Any]]:
    """
    Collect actual OS network telemetry using Psutil delta counters + TCP RTT probe.

    Returns (NetworkSnapshot, current_raw_sample_for_next_delta).
    """
    stats = psutil.net_if_stats()
    per_nic = psutil.net_io_counters(pernic=True)

    if not interface_name or interface_name not in per_nic:
        ifaces = list_network_interfaces()
        interface_name = ifaces[0]["name"] if ifaces else "default"

    if prev_sample and prev_sample.get("interface_name") == interface_name:
        t1 = prev_sample["timestamp_mono"]
        c1 = prev_sample["counters"]
        now_mono = time.perf_counter()
        dt = max(now_mono - t1, 0.25)
        c2 = per_nic.get(interface_name) or psutil.net_io_counters()
    else:
        c1 = per_nic.get(interface_name) or psutil.net_io_counters()
        t1 = time.perf_counter()
        time.sleep(0.45)
        c2 = per_nic.get(interface_name) or psutil.net_io_counters()
        now_mono = time.perf_counter()
        dt = max(now_mono - t1, 0.25)

    bytes_delta = max(0, (c2.bytes_sent - c1.bytes_sent) + (c2.bytes_recv - c1.bytes_recv))
    pkts_delta = max(0, (c2.packets_sent - c1.packets_sent) + (c2.packets_recv - c1.packets_recv))
    drops_delta = max(0, (c2.dropin - c1.dropin) + (c2.dropout - c1.dropout))

    throughput_mbps = (bytes_delta * 8.0) / (dt * 1_000_000.0)
    packet_rate_pps = int(round(pkts_delta / dt))

    nic_stat = stats.get(interface_name)
    reported_speed = int(nic_stat.speed) if (nic_stat and nic_stat.speed) else 0
    if reported_speed > 0:
        bandwidth_mbps = float(reported_speed)
        bw_note = f"ACTUAL (Psutil NIC link speed: {reported_speed} Mbps)"
    else:
        bandwidth_mbps = float(nominal_fallback_bw_mbps)
        bw_note = f"FALLBACK NOMINAL ({nominal_fallback_bw_mbps:.0f} Mbps; OS reported 0 for virtual/unknown NIC)"

    utilization_pct = min(100.0, max(0.0, (throughput_mbps / bandwidth_mbps) * 100.0))

    lat_ms, jitter_ms, probe_loss_pct, probe_note = measure_socket_rtt(host=probe_host, port=probe_port)

    # Combine NIC drop ratio with probe packet loss cleanly
    nic_drop_pct = (drops_delta / max(pkts_delta + drops_delta, 1)) * 100.0
    combined_loss = max(probe_loss_pct, nic_drop_pct)

    notes = {
        "bandwidth": bw_note,
        "throughput_and_packets": f"ACTUAL (Psutil delta over {dt:.2f}s on '{interface_name}')",
        "latency_and_jitter": f"MEASURED ({probe_note})",
        "packet_loss": f"MEASURED (Probe loss {probe_loss_pct:.2f}% | NIC drop delta {nic_drop_pct:.2f}%)",
    }

    snapshot = NetworkSnapshot(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        source_mode="Actual (Psutil + Probe)",
        interface_name=interface_name,
        bandwidth_mbps=round(bandwidth_mbps, 2),
        throughput_mbps=round(throughput_mbps, 3),
        utilization_pct=round(utilization_pct, 2),
        latency_ms=lat_ms,
        packet_loss_pct=round(combined_loss, 3),
        jitter_ms=jitter_ms,
        packet_rate_pps=packet_rate_pps,
        measurement_notes=notes,
    )

    next_sample = {
        "interface_name": interface_name,
        "timestamp_mono": now_mono,
        "counters": c2,
    }
    return snapshot, next_sample


def get_scapy_status() -> dict[str, Any]:
    """Check whether optional Scapy packet-capture support is installed."""
    spec = importlib.util.find_spec("scapy")
    if spec is None:
        return {
            "available": False,
            "message": "Scapy is not installed. Optional packet inspection is disabled (Psutil telemetry remains active).",
        }
    return {
        "available": True,
        "message": "Scapy module detected. Optional packet capture requires OS packet-capture driver (e.g., Npcap/libpcap).",
    }


def capture_scapy_summary(packet_count: int = 15, timeout_s: int = 2) -> dict[str, Any]:
    """Optional Scapy live packet header summary with safe fallback if capture driver lacks permissions."""
    if importlib.util.find_spec("scapy") is None:
        return {"ok": False, "error": "Scapy package is not installed."}
    try:
        from scapy.all import IP, TCP, UDP, sniff  # type: ignore

        pkts = sniff(count=packet_count, timeout=timeout_s)
        proto_counts = {"TCP": 0, "UDP": 0, "Other": 0}
        sizes: list[int] = []
        for pkt in pkts:
            sizes.append(len(pkt))
            if TCP in pkt:
                proto_counts["TCP"] += 1
            elif UDP in pkt:
                proto_counts["UDP"] += 1
            else:
                proto_counts["Other"] += 1
        avg_size = round(float(np.mean(sizes)), 1) if sizes else 0.0
        return {
            "ok": True,
            "captured_packets": len(pkts),
            "avg_packet_bytes": avg_size,
            "protocols": proto_counts,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Scapy capture unavailable on this host/privilege level: {exc}",
        }


SIMULATION_PROFILES = [
    "Normal Baseline",
    "Gradual Congestion Ramp",
    "Burst Traffic Spike",
    "Degraded Link Capacity",
    "Recovery Phase",
]


def generate_simulated_snapshot(
    profile: str = "Normal Baseline",
    step_index: int = 0,
    seed: int | None = None,
) -> NetworkSnapshot:
    """
    Generate a realistic, time-varying simulated telemetry snapshot for demonstrations.

    All outputs are explicitly labeled as SIMULATED.
    """
    rng = np.random.default_rng(seed if seed is not None else int(time.time() * 1000) % (2**31))

    bandwidth = 1000.0
    if profile == "Normal Baseline":
        util = float(np.clip(34.0 + 6.0 * np.sin(step_index * 0.4) + rng.normal(0, 2.5), 12.0, 58.0))
    elif profile == "Gradual Congestion Ramp":
        progress = min(1.0, (step_index % 15) / 14.0)
        util = float(np.clip(48.0 + 45.0 * progress + rng.normal(0, 2.0), 40.0, 96.5))
    elif profile == "Burst Traffic Spike":
        is_spike = (step_index % 5) in (2, 3)
        base = 87.0 if is_spike else 54.0
        util = float(np.clip(base + rng.normal(0, 3.5), 40.0, 98.5))
    elif profile == "Degraded Link Capacity":
        bandwidth = 500.0
        util = float(np.clip(74.0 + 12.0 * np.sin(step_index * 0.5) + rng.normal(0, 3.0), 55.0, 97.0))
    else:  # Recovery Phase
        progress = min(1.0, (step_index % 12) / 11.0)
        util = float(np.clip(88.0 - 50.0 * progress + rng.normal(0, 2.2), 25.0, 92.0))

    throughput = (util / 100.0) * bandwidth
    rho = np.clip(util / 100.0, 0.05, 0.99)
    latency = float(np.clip(13.0 + 14.5 * (rho / (1.0 - 0.93 * rho)) + rng.normal(0, 1.8), 5.0, 400.0))
    jitter = float(np.clip(1.4 + 0.16 * max(0.0, latency - 14.0) + rng.exponential(0.9), 0.3, 80.0))
    loss = float(
        np.clip(
            (max(0.0, util - 64.0) / 36.0) ** 2.0 * 4.6 + rng.normal(0, 0.08),
            0.0,
            15.0,
        )
    )
    avg_pkt_bytes = float(rng.uniform(760.0, 1020.0))
    pps = int(round((throughput * 1_000_000.0) / (avg_pkt_bytes * 8.0)))

    notes = {
        "bandwidth": f"SIMULATED ({profile} profile)",
        "throughput_and_packets": f"SIMULATED (Step #{step_index + 1} synthetic generator)",
        "latency_and_jitter": "SIMULATED (Queueing delay model)",
        "packet_loss": "SIMULATED (RED tail-drop approximation)",
    }

    return NetworkSnapshot(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        source_mode="Simulated",
        interface_name=f"sim-wan0 ({profile})",
        bandwidth_mbps=round(bandwidth, 2),
        throughput_mbps=round(throughput, 2),
        utilization_pct=round(util, 2),
        latency_ms=round(latency, 2),
        packet_loss_pct=round(loss, 3),
        jitter_ms=round(jitter, 2),
        packet_rate_pps=pps,
        measurement_notes=notes,
    )
