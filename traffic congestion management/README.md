# NetPredict – Intelligent Network Congestion Prediction & Management System

**NetPredict** is a Network Operations Centre (NOC)-style Python and Streamlit application designed for Computer Networks analysis, **5-minute-ahead ML congestion forecasting**, real vs. simulated telemetry monitoring, congestion mitigation simulation, and diagnostic reporting.

---

## 1. Key Capabilities

1. **Overview Dashboard**
   - Live status banner, available bandwidth, network utilization, throughput, latency (RTT), packet loss, packet transmission rate (`pps`), and calibrated `+5 min` congestion risk indicator.
   - Historical & live utilization trend visualization with warning/critical thresholds.
   - Recent congestion events and session activity log.

2. **Network Monitoring (`netpredict/network_monitor.py`)**
   - **Actual Monitoring**: Uses `psutil` per-NIC I/O counters (`bytes_sent`, `bytes_recv`, `packets_sent`, `packets_recv`, `dropin`, `dropout`, `net_if_stats().speed`) and multi-probe TCP socket RTT measurements to collect live throughput, packet rate, latency, jitter, and probe/NIC packet loss.
   - **Optional Scapy Integration**: Gracefully detects if `scapy` and an OS packet-capture driver (e.g. Npcap/libpcap) are installed without failing when absent.
   - **Simulated Monitoring**: Five realistic traffic profiles (*Normal Baseline*, *Gradual Congestion Ramp*, *Burst Traffic Spike*, *Degraded Link Capacity*, *Recovery Phase*) clearly labeled as `Simulated`.
   - **Manual Parameter Entry**: Allows operators to inject custom measurements.

3. **Congestion Prediction (`netpredict/ml_pipeline.py`)**
   - Predicts future congestion category (`Normal`, `Moderate Risk`, `High Risk`) **5 minutes ahead** (`t + 5 min`).
   - Uses a `RandomForestClassifier` trained on a 10-day, 1-minute resolution synthetic time-series dataset (`14,400` rows) with:
     - Median imputation (`SimpleImputer`) for missing values
     - Physical bounds validation (`FEATURE_BOUNDS`)
     - Feature selection (`SelectFromModel`)
     - Chronological time-aware train / calibration / test split with a 5-minute purge gap to prevent data leakage
     - Sigmoid probability calibration (`CalibratedClassifierCV` with `FrozenEstimator`)
   - Supports **Manual Entry**, **CSV Dataset Upload** (`data/sample_upload.csv`), and **Live/Simulated Monitoring Streams**.
   - Outputs input parameters, predicted category, calibrated class probabilities, prediction horizon (`+5 minutes`), top contributing parameters, and tailored management recommendations.

4. **Congestion Management Simulation (`netpredict/congestion_manager.py`)**
   - Demonstrates corrective controls: **Bandwidth Allocation**, **Multi-Path Load Balancing**, **Unnecessary Traffic Reduction**, and **QoS Traffic Prioritization (DSCP EF/AF)**.
   - Computes queueing-theory-based **before-and-after comparisons** of utilization, latency, and packet loss (including protected critical-flow performance) and re-runs the ML predictor on post-mitigation metrics.
   - Clearly labeled as a mathematical simulation (no router/OS network interfaces are modified).

5. **Analytics & Reports (`netpredict/reporting.py`)**
   - Historical traffic multi-metric charts and filtered congestion event logs.
   - Honest test-set evaluation metrics (Accuracy, Weighted Precision, Weighted Recall, Weighted F1, Macro F1, Log Loss, Brier calibration scores) and interactive Plotly + Matplotlib Confusion Matrix & Feature Importances.
   - Downloadable CSV reports for historical dataset, session telemetry, prediction logs, and evaluation summaries.

---

## 2. Project Structure

```text
traffic congestion management/
├── app.py                        # Streamlit NOC dashboard application
├── train_model.py                # CLI script to generate data, train, evaluate & save model
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation & viva reference
├── netpredict/
│   ├── __init__.py
│   ├── config.py                 # Paths, feature schemas, validation bounds, NOC palette
│   ├── data_generator.py         # Reproducible 10-day time-series dataset & sample CSV generator
│   ├── ml_pipeline.py            # Preprocessing, feature selection, RF training, calibration, explainability
│   ├── network_monitor.py        # Psutil real monitoring, RTT probe, optional Scapy, simulator
│   ├── congestion_manager.py     # Queueing & QoS mitigation simulator
│   ├── reporting.py              # CSV persistence & congestion event extraction
│   └── ui_components.py          # Dark NOC CSS theme, cards, Plotly & Matplotlib charts
├── data/
│   ├── network_traffic_dataset.csv
│   └── sample_upload.csv
├── models/
│   ├── congestion_rf_model.joblib
│   └── model_metadata.json
└── tests/
    └── test_netpredict.py        # Automated unit & integration test suite
```

---

## 3. Setup & Execution

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Generate Dataset & Train Model
```bash
python train_model.py
```

### Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

### Launch NetPredict Dashboard
```bash
streamlit run app.py
```

---

## 4. Viva / Project Defense Notes

- **Why is the train/test split chronological with a 5-minute purge gap?**  
  Random k-fold or shuffled splits leak adjacent time-series rows (e.g., `t+1` in test and `t` in train) into training, inflating accuracy artificially. NetPredict splits strictly chronologically (`60%` train, `15%` calibration, `25%` test) with a 5-row purge gap matching the `+5 min` prediction horizon.
- **How are probabilities calibrated?**  
  Tree ensembles can output uncalibrated confidence scores. NetPredict applies `CalibratedClassifierCV` (sigmoid/Platt scaling) on a separate chronological calibration slice and verifies calibration via Brier score and log loss.
- **How does NetPredict avoid fake live metrics?**  
  Actual OS NIC counters (`psutil`) and TCP RTT probes are tagged `[Actual (Psutil + Probe)]`; synthetic demonstration profiles are tagged `[Simulated]`; operator entries are tagged `[Manual]`; and Congestion Management results carry a simulation disclaimer.
