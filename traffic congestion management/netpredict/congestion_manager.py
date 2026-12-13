"""Congestion management simulation engine using queueing and QoS principles.

All network improvements computed here are explicitly labeled as simulations and
do not modify live OS routing tables or hardware router configurations.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass
class ManagementPolicy:
    bandwidth_boost_pct: float = 0.0        # e.g., +0% to +100% reserve link / capacity allocation
    load_balancing_split_pct: float = 0.0   # % of total traffic offloaded to secondary ECMP path
    non_critical_throttle_pct: float = 0.0  # % reduction of unnecessary/bulk traffic (P2P/backups)
    qos_prioritization_enabled: bool = False
    critical_traffic_share_pct: float = 40.0  # Share of traffic that is mission-critical (VoIP/ERP)


@dataclass
class ManagementSimulationResult:
    simulation_disclaimer: str
    applied_measures: list[str]
    before: dict[str, float]
    after: dict[str, float]
    critical_slice_after: dict[str, float]
    improvements: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _queue_latency(util_pct: float, base_rtt_ms: float = 13.0) -> float:
    rho = float(np.clip(util_pct / 100.0, 0.01, 0.992))
    return float(np.clip(base_rtt_ms + 14.0 * (rho / (1.0 - 0.93 * rho)), 4.0, 480.0))


def _tail_drop_loss(util_pct: float) -> float:
    if util_pct <= 64.0:
        return 0.02
    return float(np.clip(((util_pct - 64.0) / 36.0) ** 2.05 * 4.8, 0.02, 16.0))


def simulate_congestion_management(
    current_metrics: dict[str, float],
    policy: ManagementPolicy,
) -> ManagementSimulationResult:
    """
    Simulate the effect of corrective congestion management actions on utilization,
    latency, jitter, packet loss, and critical-flow performance.
    """
    bw_before = max(float(current_metrics.get("bandwidth_mbps", 1000.0)), 1.0)
    tp_before = max(float(current_metrics.get("throughput_mbps", 500.0)), 0.0)
    util_before = float(
        np.clip(current_metrics.get("utilization_pct", (tp_before / bw_before) * 100.0), 0.0, 100.0)
    )
    lat_before = max(float(current_metrics.get("latency_ms", _queue_latency(util_before))), 1.0)
    loss_before = max(float(current_metrics.get("packet_loss_pct", _tail_drop_loss(util_before))), 0.0)
    jit_before = max(float(current_metrics.get("jitter_ms", 4.0)), 0.1)

    applied: list[str] = []

    # 1. Bandwidth allocation (increase effective primary link capacity)
    bw_after = bw_before * (1.0 + max(0.0, policy.bandwidth_boost_pct) / 100.0)
    if policy.bandwidth_boost_pct > 0:
        applied.append(f"Bandwidth Allocation (+{policy.bandwidth_boost_pct:.0f}% reserve capacity)")

    # 2. Reducing unnecessary / non-critical bulk traffic
    non_critical_fraction = 1.0 - np.clip(policy.critical_traffic_share_pct / 100.0, 0.1, 0.9)
    reduced_fraction = non_critical_fraction * np.clip(policy.non_critical_throttle_pct / 100.0, 0.0, 0.85)
    tp_after_throttle = tp_before * (1.0 - reduced_fraction)
    if policy.non_critical_throttle_pct > 0:
        applied.append(
            f"Unnecessary Traffic Reduction (-{policy.non_critical_throttle_pct:.0f}% on non-critical flows)"
        )

    # 3. Load balancing simulation (offload traffic share to alternate path)
    offload_frac = np.clip(policy.load_balancing_split_pct / 100.0, 0.0, 0.65)
    tp_primary_after = tp_after_throttle * (1.0 - offload_frac)
    if policy.load_balancing_split_pct > 0:
        applied.append(f"Multi-Path Load Balancing ({policy.load_balancing_split_pct:.0f}% traffic offloaded)")

    util_after = (
        float(np.clip(util_before * (tp_primary_after / tp_before) * (bw_before / bw_after), 0.0, 99.5))
        if tp_before > 0
        else float(np.clip((tp_primary_after / bw_after) * 100.0, 0.0, 99.5))
    )

    # Recompute aggregate latency, jitter, and packet loss via queueing sensitivity scaling
    baseline_lat_before = _queue_latency(util_before)
    baseline_lat_after = _queue_latency(util_after)
    lat_scale = baseline_lat_after / max(baseline_lat_before, 1.0)
    lat_after = float(np.clip(lat_before * lat_scale, 1.0, lat_before if util_after <= util_before else 480.0))

    baseline_loss_before = _tail_drop_loss(util_before)
    baseline_loss_after = _tail_drop_loss(util_after)
    loss_scale = baseline_loss_after / max(baseline_loss_before, 0.02)
    loss_after = float(np.clip(loss_before * loss_scale, 0.0, 20.0))

    jit_after = float(np.clip(jit_before * (0.35 + 0.65 * lat_scale), 0.1, 100.0))

    # 4. QoS Traffic Prioritization & Critical Traffic Protection (DSCP Strict/WFQ simulation)
    # Critical flows experience effective utilization proportional to their protected queue share
    if policy.qos_prioritization_enabled:
        applied.append("QoS Traffic Prioritization & Critical Flow Protection (DSCP EF/AF Queueing)")
        # Overall weighted link latency improves slightly from head-of-line scheduling efficiency
        lat_after = float(np.clip(round(lat_after * 0.92, 2), 1.0, lat_before if util_after <= util_before else 480.0))
        jit_after = float(np.clip(round(jit_after * 0.88, 2), 0.1, 100.0))
        critical_eff_util = min(util_after, max(min(util_after, 15.0), util_after * (policy.critical_traffic_share_pct / 100.0) * 1.15))
        crit_lat = float(np.clip(lat_after * 0.56, 1.0, lat_after))
        crit_loss = float(np.clip(loss_after * 0.15, 0.0, loss_after))
        crit_jit = float(np.clip(jit_after * 0.40, 0.1, jit_after))
    else:
        critical_eff_util = util_after
        crit_lat = lat_after
        crit_loss = loss_after
        crit_jit = jit_after

    if not applied:
        applied.append("Baseline (No corrective policies enabled)")

    before_dict = {
        "bandwidth_mbps": round(bw_before, 2),
        "throughput_mbps": round(tp_before, 2),
        "utilization_pct": round(util_before, 2),
        "latency_ms": round(lat_before, 2),
        "packet_loss_pct": round(loss_before, 3),
        "jitter_ms": round(jit_before, 2),
    }

    after_dict = {
        "bandwidth_mbps": round(bw_after, 2),
        "throughput_mbps": round(tp_primary_after, 2),
        "utilization_pct": round(util_after, 2),
        "latency_ms": round(lat_after, 2),
        "packet_loss_pct": round(loss_after, 3),
        "jitter_ms": round(jit_after, 2),
    }

    critical_dict = {
        "effective_utilization_pct": round(critical_eff_util, 2),
        "latency_ms": round(crit_lat, 2),
        "packet_loss_pct": round(crit_loss, 3),
        "jitter_ms": round(crit_jit, 2),
    }

    improvements = {
        "utilization_reduction_pct_pts": round(util_before - util_after, 2),
        "latency_reduction_ms": round(lat_before - lat_after, 2),
        "latency_reduction_pct": round(((lat_before - lat_after) / max(lat_before, 1e-6)) * 100.0, 1),
        "packet_loss_reduction_pct_pts": round(loss_before - loss_after, 3),
        "critical_latency_reduction_pct": round(((lat_before - crit_lat) / max(lat_before, 1e-6)) * 100.0, 1),
    }

    return ManagementSimulationResult(
        simulation_disclaimer=(
            "SIMULATED MANAGEMENT OUTCOME: Values are modeled via queueing and QoS scheduling "
            "approximations for demonstration. No live router, switch, or OS NIC settings were altered."
        ),
        applied_measures=applied,
        before=before_dict,
        after=after_dict,
        critical_slice_after=critical_dict,
        improvements=improvements,
    )
