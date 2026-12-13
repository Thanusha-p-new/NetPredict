"""Automated unit and integration tests for NetPredict."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from netpredict.config import CORE_FEATURES, DATASET_PATH, SAMPLE_UPLOAD_PATH
from netpredict.congestion_manager import ManagementPolicy, simulate_congestion_management
from netpredict.data_generator import generate_network_dataset
from netpredict.ml_pipeline import load_model_bundle, predict_congestion
from netpredict.network_monitor import (
    SIMULATION_PROFILES,
    collect_psutil_snapshot,
    generate_simulated_snapshot,
    list_network_interfaces,
)
from netpredict.reporting import (
    append_prediction_records,
    append_telemetry_record,
    extract_congestion_events,
    load_prediction_history,
    load_telemetry_history,
)


class TestNetPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle, cls.metadata = load_model_bundle()

    def test_dataset_generation_and_target_horizon(self) -> None:
        df = generate_network_dataset(n_minutes=300, seed=7)
        self.assertEqual(len(df), 300)
        for col in CORE_FEATURES + ["current_congestion_state", "target_congestion_5m"]:
            self.assertIn(col, df.columns)
        self.assertFalse(df["target_congestion_5m"].isna().any())

    def test_model_metadata_has_honest_evaluation(self) -> None:
        metrics = self.metadata["metrics"]
        for key in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "log_loss"):
            self.assertIn(key, metrics)
            self.assertGreater(metrics[key], 0.0)
        cm = self.metadata["confusion_matrix"]
        self.assertEqual(len(cm), 3)
        self.assertEqual(sum(sum(row) for row in cm), self.metadata["test_samples"])

    def test_prediction_scenarios_and_explainability(self) -> None:
        healthy = pd.DataFrame(
            [
                {
                    "bandwidth_mbps": 1000.0,
                    "throughput_mbps": 280.0,
                    "utilization_pct": 28.0,
                    "latency_ms": 15.0,
                    "packet_loss_pct": 0.02,
                    "jitter_ms": 1.8,
                    "packet_rate_pps": 32000,
                }
            ]
        )
        res_h, exp_h, val_h = predict_congestion(healthy, bundle=self.bundle)
        self.assertTrue(val_h.is_valid)
        self.assertEqual(res_h.iloc[0]["predicted_category"], "Normal")
        self.assertEqual(exp_h[0]["prediction_horizon"], "+5 minutes")
        self.assertGreater(len(exp_h[0]["drivers"]), 0)

        congested = pd.DataFrame(
            [
                {
                    "bandwidth_mbps": 1000.0,
                    "throughput_mbps": 930.0,
                    "utilization_pct": 93.0,
                    "latency_ms": 150.0,
                    "packet_loss_pct": 4.2,
                    "jitter_ms": 34.0,
                    "packet_rate_pps": 135000,
                }
            ]
        )
        res_c, exp_c, val_c = predict_congestion(congested, bundle=self.bundle)
        self.assertTrue(val_c.is_valid)
        self.assertEqual(res_c.iloc[0]["predicted_category"], "High Risk")
        self.assertIn("Immediate Action Required", exp_c[0]["recommended_action"])

    def test_missing_and_invalid_input_handling(self) -> None:
        partial_missing = pd.DataFrame(
            [
                {
                    "bandwidth_mbps": 1000.0,
                    "throughput_mbps": 650.0,
                    "utilization_pct": np.nan,
                    "latency_ms": 42.0,
                    "packet_loss_pct": np.nan,
                    "jitter_ms": 8.0,
                    "packet_rate_pps": 72000,
                }
            ]
        )
        pred_df, _, val_res = predict_congestion(partial_missing, bundle=self.bundle)
        self.assertTrue(val_res.is_valid)
        self.assertEqual(len(pred_df), 1)
        self.assertGreater(len(val_res.warnings), 0)

        invalid_df = pd.DataFrame(
            [
                {
                    "bandwidth_mbps": -50.0,
                    "throughput_mbps": 500.0,
                    "utilization_pct": 140.0,
                    "latency_ms": 20.0,
                    "packet_loss_pct": 0.5,
                    "jitter_ms": 3.0,
                    "packet_rate_pps": 25000,
                }
            ]
        )
        _, _, bad_res = predict_congestion(invalid_df, bundle=self.bundle)
        self.assertFalse(bad_res.is_valid)
        self.assertGreaterEqual(len(bad_res.errors), 2)

    def test_sample_csv_batch_prediction(self) -> None:
        sample_df = pd.read_csv(SAMPLE_UPLOAD_PATH)
        pred_df, explanations, val_res = predict_congestion(sample_df, bundle=self.bundle)
        self.assertTrue(val_res.is_valid)
        self.assertEqual(len(pred_df), len(sample_df))
        self.assertEqual(len(explanations), len(sample_df))

    def test_psutil_and_simulated_monitoring(self) -> None:
        ifaces = list_network_interfaces()
        self.assertGreater(len(ifaces), 0)
        snap, next_s = collect_psutil_snapshot(prev_sample=None, probe_host="127.0.0.1", probe_port=65530)
        self.assertEqual(snap.source_mode, "Actual (Psutil + Probe)")
        self.assertGreater(snap.bandwidth_mbps, 0.0)
        self.assertIn("interface_name", next_s)

        for idx, prof in enumerate(SIMULATION_PROFILES):
            sim = generate_simulated_snapshot(profile=prof, step_index=idx, seed=10 + idx)
            self.assertEqual(sim.source_mode, "Simulated")
            self.assertGreaterEqual(sim.utilization_pct, 0.0)

    def test_congestion_management_simulation(self) -> None:
        base = {
            "bandwidth_mbps": 1000.0,
            "throughput_mbps": 900.0,
            "utilization_pct": 90.0,
            "latency_ms": 115.0,
            "packet_loss_pct": 3.0,
            "jitter_ms": 22.0,
        }
        policy = ManagementPolicy(
            bandwidth_boost_pct=25.0,
            load_balancing_split_pct=20.0,
            non_critical_throttle_pct=30.0,
            qos_prioritization_enabled=True,
            critical_traffic_share_pct=40.0,
        )
        res = simulate_congestion_management(base, policy)
        self.assertIn("SIMULATED", res.simulation_disclaimer)
        self.assertLess(res.after["utilization_pct"], res.before["utilization_pct"])
        self.assertLess(res.after["latency_ms"], res.before["latency_ms"])
        self.assertLess(res.after["packet_loss_pct"], res.before["packet_loss_pct"])
        self.assertLess(res.critical_slice_after["latency_ms"], res.after["latency_ms"])

        # Zero-policy baseline should preserve idle metrics without phantom inflation
        idle = {
            "bandwidth_mbps": 1000.0,
            "throughput_mbps": 0.5,
            "utilization_pct": 0.05,
            "latency_ms": 14.0,
            "packet_loss_pct": 0.0,
            "jitter_ms": 1.2,
        }
        res_noop = simulate_congestion_management(idle, ManagementPolicy())
        self.assertEqual(res_noop.after["utilization_pct"], res_noop.before["utilization_pct"])
        self.assertEqual(res_noop.after["latency_ms"], res_noop.before["latency_ms"])

    def test_chronological_csv_sort_and_purge_gap(self) -> None:
        # Verify 5-minute purge gap between train, calibration, and test splits
        expected_total = (
            self.metadata["train_samples"]
            + self.metadata["calibration_samples"]
            + self.metadata["test_samples"]
            + 2 * 5
        )
        self.assertEqual(expected_total, self.metadata["dataset_rows"])

        # Reverse-chronological CSV should be sorted chronologically before rolling features
        sample_df = pd.read_csv(SAMPLE_UPLOAD_PATH)
        reversed_df = sample_df.iloc[::-1].reset_index(drop=True)
        pred_forward, _, _ = predict_congestion(sample_df, bundle=self.bundle)
        pred_rev, _, _ = predict_congestion(reversed_df, bundle=self.bundle)
        self.assertEqual(
            pred_forward["predicted_category"].tolist(),
            pred_rev["predicted_category"].tolist(),
        )

    def test_fresh_state_regeneration(self) -> None:
        from netpredict.reporting import load_historical_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv = Path(tmpdir) / "fresh_dataset.csv"
            df = load_historical_dataset(path=tmp_csv)
            self.assertTrue(tmp_csv.exists())
            self.assertGreater(len(df), 1000)

    def test_reporting_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_tel = Path(tmpdir) / "tel.csv"
            tmp_pred = Path(tmpdir) / "pred.csv"
            append_telemetry_record({"timestamp": "2026-12-13 12:00:00", "utilization_pct": 55.0}, path=tmp_tel)
            tel_df = load_telemetry_history(path=tmp_tel)
            self.assertEqual(len(tel_df), 1)

            pred_row = pd.DataFrame([{"predicted_category": "Normal", "elevated_risk_prob_pct": 12.5}])
            append_prediction_records(pred_row, input_source="UnitTest", path=tmp_pred)
            pred_df = load_prediction_history(path=tmp_pred)
            self.assertEqual(len(pred_df), 1)

        full_df = pd.read_csv(DATASET_PATH)
        events = extract_congestion_events(full_df, max_events=10)
        self.assertGreater(len(events), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
