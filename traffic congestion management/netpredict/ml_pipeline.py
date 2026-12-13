"""Machine Learning pipeline for 5-minute-ahead network congestion prediction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from netpredict.config import (
    ALL_CANDIDATE_FEATURES,
    CLASS_LABELS,
    CLASS_TO_INT,
    CORE_FEATURES,
    DATASET_PATH,
    FEATURE_BOUNDS,
    FEATURE_DISPLAY_NAMES,
    HEALTHY_BASELINES,
    INT_TO_CLASS,
    METADATA_PATH,
    MODEL_PATH,
    PREDICTION_HORIZON_MINUTES,
)
from netpredict.data_generator import save_datasets


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    cleaned_df: pd.DataFrame


def engineer_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered time-series and interaction features from raw telemetry.

    When evaluating a single snapshot (len == 1), trend deltas default cleanly to 0.0
    and rolling mean defaults to the current utilization value.
    """
    out = df.copy()

    # Coerce numeric columns safely so invalid strings become NaN for imputation/validation
    for col in CORE_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    # Derive utilization if missing while bandwidth & throughput are present
    missing_util = out["utilization_pct"].isna() & out["bandwidth_mbps"].notna() & out["throughput_mbps"].notna()
    out.loc[missing_util, "utilization_pct"] = (
        (out.loc[missing_util, "throughput_mbps"] / out.loc[missing_util, "bandwidth_mbps"].replace(0, np.nan)) * 100.0
    ).clip(0.0, 100.0)

    if len(out) >= 2:
        out["utilization_delta_5m"] = out["utilization_pct"] - out["utilization_pct"].shift(5).fillna(
            out["utilization_pct"].iloc[0]
        )
        out["latency_delta_5m"] = out["latency_ms"] - out["latency_ms"].shift(5).fillna(out["latency_ms"].iloc[0])
        out["utilization_rolling_mean_5m"] = (
            out["utilization_pct"].rolling(window=5, min_periods=1).mean()
        )
    else:
        out["utilization_delta_5m"] = 0.0
        out["latency_delta_5m"] = 0.0
        out["utilization_rolling_mean_5m"] = out["utilization_pct"]

    bw_safe = out["bandwidth_mbps"].replace(0, np.nan)
    out["throughput_to_bandwidth_ratio"] = (out["throughput_mbps"] / bw_safe).clip(0.0, 1.5)
    out["loss_latency_interaction"] = (out["packet_loss_pct"] * out["latency_ms"]).clip(0.0, 50000.0)

    return out


def validate_input_dataframe(df: pd.DataFrame, allow_partial_missing: bool = True) -> ValidationResult:
    """Validate uploaded or manual network parameter DataFrames against physical bounds."""
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return ValidationResult(False, ["Input dataset is empty."], [], pd.DataFrame())

    cleaned = df.copy()
    missing_cols = [c for c in CORE_FEATURES if c not in cleaned.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return ValidationResult(False, errors, warnings, cleaned)

    for col in CORE_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        # Replace infinities with NaN
        inf_mask = np.isinf(cleaned[col].to_numpy(dtype=float, na_value=np.nan))
        if inf_mask.any():
            warnings.append(f"Infinite values in '{col}' were converted to missing and imputed.")
            cleaned.loc[inf_mask, col] = np.nan

        nan_count = int(cleaned[col].isna().sum())
        if nan_count > 0:
            if not allow_partial_missing:
                errors.append(f"Column '{col}' contains {nan_count} missing or non-numeric value(s).")
            elif nan_count == len(cleaned):
                warnings.append(f"Column '{col}' is entirely missing; model median imputer will populate it.")
            else:
                warnings.append(f"Column '{col}' has {nan_count} missing value(s); median imputation will be applied.")

        low, high = FEATURE_BOUNDS[col]
        invalid_low = cleaned[col].dropna() < low
        invalid_high = cleaned[col].dropna() > high
        if invalid_low.any() or invalid_high.any():
            errors.append(
                f"Values in '{col}' must be within [{low}, {high}]. "
                f"Found out-of-range values (min={cleaned[col].min():.2f}, max={cleaned[col].max():.2f})."
            )

    # Physical consistency warning (not fatal if user tests edge cases, unless throughput >> bandwidth)
    if (cleaned["throughput_mbps"].notna() & cleaned["bandwidth_mbps"].notna()).any():
        exceed_mask = cleaned["throughput_mbps"] > cleaned["bandwidth_mbps"] * 1.05
        if exceed_mask.any():
            warnings.append(
                "Throughput exceeds available bandwidth on some rows; utilization ratio will reflect saturation."
            )

    return ValidationResult(len(errors) == 0, errors, warnings, cleaned)


def train_and_evaluate_model(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train a Random Forest congestion predictor with time-aware splits,
    feature selection, probability calibration, and honest test evaluation.
    """
    if not dataset_path.exists():
        save_datasets(dataset_path=dataset_path)

    raw_df = pd.read_csv(dataset_path)
    if "timestamp" in raw_df.columns:
        raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])
        raw_df = raw_df.sort_values("timestamp").reset_index(drop=True)

    featured_df = engineer_time_series_features(raw_df)
    featured_df = featured_df.dropna(subset=["target_congestion_5m"]).reset_index(drop=True)

    X_all = featured_df[ALL_CANDIDATE_FEATURES].copy()
    y_all = featured_df["target_congestion_5m"].map(CLASS_TO_INT).to_numpy()

    n_total = len(featured_df)
    gap = PREDICTION_HORIZON_MINUTES  # Purge gap to prevent horizon overlap leakage

    # Chronological 3-way split: 60% train, 15% calibration, 25% held-out test
    train_end = int(n_total * 0.60)
    calib_start = train_end + gap
    calib_end = int(n_total * 0.75)
    test_start = calib_end + gap

    X_train, y_train = X_all.iloc[:train_end], y_all[:train_end]
    X_calib, y_calib = X_all.iloc[calib_start:calib_end], y_all[calib_start:calib_end]
    X_test, y_test = X_all.iloc[test_start:], y_all[test_start:]

    # Step 1: Median imputation for missing values
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_calib_imp = imputer.transform(X_calib)
    X_test_imp = imputer.transform(X_test)

    # Step 2: Automated feature selection using an exploratory Random Forest
    selector_rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    selector_rf.fit(X_train_imp, y_train)
    selector = SelectFromModel(selector_rf, threshold="0.35*mean", prefit=True)
    selected_mask = selector.get_support()
    selected_features = [f for f, keep in zip(ALL_CANDIDATE_FEATURES, selected_mask) if keep]

    # Guarantee at least the 7 core features are retained for operational interpretability
    for core_f in CORE_FEATURES:
        if core_f not in selected_features:
            selected_features.append(core_f)

    selected_indices = [ALL_CANDIDATE_FEATURES.index(f) for f in selected_features]

    # Step 3: Train primary Random Forest classifier on selected features
    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train_imp[:, selected_indices], y_train)

    # Step 4: Calibrate predicted probabilities on the chronological calibration slice
    calibrated_clf = CalibratedClassifierCV(
        estimator=FrozenEstimator(rf_model),
        method="sigmoid",
    )
    calibrated_clf.fit(X_calib_imp[:, selected_indices], y_calib)

    # Step 5: Evaluate strictly on the untouched future test split
    y_pred = calibrated_clf.predict(X_test_imp[:, selected_indices])
    y_proba = calibrated_clf.predict_proba(X_test_imp[:, selected_indices])

    acc = float(accuracy_score(y_test, y_pred))
    prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist()
    ll = float(log_loss(y_test, y_proba, labels=[0, 1, 2]))

    # Multi-class one-vs-rest Brier score for calibration verification
    brier_per_class = {}
    for idx, label in INT_TO_CLASS.items():
        brier_per_class[label] = float(brier_score_loss((y_test == idx).astype(int), y_proba[:, idx]))

    cls_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    feature_importances = {
        feat: float(imp)
        for feat, imp in zip(selected_features, rf_model.feature_importances_)
    }
    feature_importances = dict(sorted(feature_importances.items(), key=lambda x: x[1], reverse=True))

    # Persist bundle (imputer + selected_indices + calibrated classifier + base rf for explainability)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "imputer": imputer,
        "candidate_features": ALL_CANDIDATE_FEATURES,
        "selected_features": selected_features,
        "selected_indices": selected_indices,
        "base_rf": rf_model,
        "calibrated_model": calibrated_clf,
        "class_labels": CLASS_LABELS,
    }
    joblib.dump(bundle, model_path)

    test_timestamps = (
        featured_df["timestamp"].iloc[test_start:].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        if "timestamp" in featured_df.columns
        else []
    )
    train_range = (
        f"{featured_df['timestamp'].iloc[0]} -> {featured_df['timestamp'].iloc[train_end - 1]}"
        if "timestamp" in featured_df.columns
        else f"rows 0..{train_end - 1}"
    )
    test_range = (
        f"{featured_df['timestamp'].iloc[test_start]} -> {featured_df['timestamp'].iloc[-1]}"
        if "timestamp" in featured_df.columns
        else f"rows {test_start}..{n_total - 1}"
    )

    metadata = {
        "model_type": "RandomForestClassifier + Sigmoid Probability Calibration",
        "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_rows": int(n_total),
        "split_strategy": "Chronological time-aware split with 5-minute purge gap (60% train / 15% calibration / 25% test)",
        "train_samples": int(len(X_train)),
        "calibration_samples": int(len(X_calib)),
        "test_samples": int(len(X_test)),
        "train_time_range": train_range,
        "test_time_range": test_range,
        "candidate_features": ALL_CANDIDATE_FEATURES,
        "selected_features": selected_features,
        "class_distribution_full": {
            label: int((y_all == idx).sum()) for idx, label in INT_TO_CLASS.items()
        },
        "class_distribution_test": {
            label: int((y_test == idx).sum()) for idx, label in INT_TO_CLASS.items()
        },
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec_w, 4),
            "recall_weighted": round(rec_w, 4),
            "f1_weighted": round(f1_w, 4),
            "f1_macro": round(f1_macro, 4),
            "log_loss": round(ll, 4),
            "brier_score_per_class": {k: round(v, 4) for k, v in brier_per_class.items()},
        },
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "feature_importances": {k: round(v, 4) for k, v in feature_importances.items()},
        "test_sample_preview": {
            "timestamps": test_timestamps[-200:],
            "y_true": [INT_TO_CLASS[int(v)] for v in y_test[-200:]],
            "y_pred": [INT_TO_CLASS[int(v)] for v in y_pred[-200:]],
            "high_risk_prob": [round(float(p), 4) for p in y_proba[-200:, 2]],
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load saved ML bundle and metadata, training first if artifacts do not exist yet."""
    if not model_path.exists() or not metadata_path.exists():
        train_and_evaluate_model(model_path=model_path, metadata_path=metadata_path)

    bundle = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return bundle, metadata


def explain_prediction(
    row_features: dict[str, float],
    feature_importances: dict[str, float],
    predicted_class: str,
) -> tuple[list[dict[str, Any]], str]:
    """
    Generate transparent per-prediction contributing parameter explanations and
    a tailored congestion management recommendation.
    """
    contributions: list[dict[str, Any]] = []

    for feat, imp in feature_importances.items():
        val = float(row_features.get(feat, np.nan))
        if np.isnan(val):
            continue
        baseline = HEALTHY_BASELINES.get(feat, val)
        denom = max(abs(baseline), 1.0)

        # Higher bandwidth is healthier; for all other metrics higher values indicate stress
        if feat == "bandwidth_mbps":
            rel_stress = max(0.0, (baseline - val) / denom)
            direction = "Reduced capacity" if val < baseline * 0.9 else "Adequate capacity"
        elif feat in ("utilization_delta_5m", "latency_delta_5m"):
            rel_stress = max(0.0, val / (10.0 if feat == "utilization_delta_5m" else 20.0))
            direction = "Rising trend" if val > 1.5 else ("Falling trend" if val < -1.5 else "Stable")
        else:
            rel_stress = max(0.0, (val - baseline) / denom)
            direction = "Elevated" if val > baseline * 1.25 else "Within baseline"

        score = imp * (0.25 + min(rel_stress, 4.0))
        contributions.append(
            {
                "feature": feat,
                "display_name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "value": round(val, 3),
                "baseline": baseline,
                "importance": round(imp, 4),
                "impact_score": round(score, 4),
                "status": direction,
            }
        )

    contributions.sort(key=lambda x: x["impact_score"], reverse=True)
    top_drivers = contributions[:4]

    # Tailored recommendation based on predicted risk + top stressed parameters
    util = float(row_features.get("utilization_pct", 0.0))
    loss = float(row_features.get("packet_loss_pct", 0.0))
    lat = float(row_features.get("latency_ms", 0.0))
    jit = float(row_features.get("jitter_ms", 0.0))
    bw = float(row_features.get("bandwidth_mbps", 1000.0))

    if predicted_class == "High Risk":
        actions = []
        if util >= 78.0 or bw < 800.0:
            actions.append("activate multi-path load balancing and allocate reserve bandwidth")
        if loss >= 1.2:
            actions.append("rate-limit non-critical bulk/backup traffic (25-35% cap)")
        if lat >= 60.0 or jit >= 15.0:
            actions.append("enforce strict QoS priority queuing (DSCP EF/AF) for real-time flows")
        if not actions:
            actions.append("engage proactive traffic shaping and bandwidth reservation")
        recommendation = "Immediate Action Required: " + "; ".join(actions).capitalize() + "."
    elif predicted_class == "Moderate Risk":
        actions = []
        if util >= 60.0:
            actions.append("shift elastic background traffic to secondary path")
        if lat >= 38.0 or jit >= 8.0:
            actions.append("enable weighted fair queuing to protect latency-sensitive flows")
        if not actions:
            actions.append("monitor 5-minute utilization slope and prepare traffic shaping policy")
        recommendation = "Preventive Action Recommended: " + "; ".join(actions).capitalize() + "."
    else:
        recommendation = (
            "No intervention required. Maintain standard QoS baseline and continuous 5-minute polling."
        )

    return top_drivers, recommendation


def predict_congestion(
    input_df: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
    historical_context_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], ValidationResult]:
    """
    Validate inputs, compute time-series features (using optional recent history for single-row predictions),
    run calibrated Random Forest prediction for +5 minutes, and return detailed explanations.
    """
    validation = validate_input_dataframe(input_df, allow_partial_missing=True)
    if not validation.is_valid:
        return pd.DataFrame(), [], validation

    if bundle is None:
        bundle, _ = load_model_bundle()

    cleaned = validation.cleaned_df.copy()

    # Sort multi-row batch inputs chronologically when valid timestamps are provided
    # so backward-looking rolling/lag features strictly reflect past observations.
    if len(cleaned) > 1 and "timestamp" in cleaned.columns:
        parsed_ts = pd.to_datetime(cleaned["timestamp"], errors="coerce")
        if parsed_ts.notna().all() and not parsed_ts.is_monotonic_increasing:
            cleaned = (
                cleaned.assign(_parsed_ts=parsed_ts)
                .sort_values("_parsed_ts")
                .drop(columns=["_parsed_ts"])
                .reset_index(drop=True)
            )

    # If predicting a single row and recent history is provided, prepend last 5 rows for accurate lag/trend features
    used_history_rows = 0
    if len(cleaned) == 1 and historical_context_df is not None and not historical_context_df.empty:
        ctx = historical_context_df.tail(5).copy()
        for col in CORE_FEATURES:
            if col not in ctx.columns:
                ctx[col] = np.nan
        combined = pd.concat([ctx[CORE_FEATURES], cleaned[CORE_FEATURES]], ignore_index=True)
        featured_all = engineer_time_series_features(combined)
        featured_target = featured_all.iloc[[-1]].reset_index(drop=True)
        used_history_rows = len(ctx)
    else:
        featured_target = engineer_time_series_features(cleaned)

    candidate_features = bundle["candidate_features"]
    selected_indices = bundle["selected_indices"]
    selected_features = bundle["selected_features"]
    imputer: SimpleImputer = bundle["imputer"]
    calibrated_model = bundle["calibrated_model"]
    base_rf: RandomForestClassifier = bundle["base_rf"]

    X_imp = imputer.transform(featured_target[candidate_features])
    X_sel = X_imp[:, selected_indices]

    preds_int = calibrated_model.predict(X_sel)
    probs = calibrated_model.predict_proba(X_sel)

    global_imp = {
        feat: float(imp) for feat, imp in zip(selected_features, base_rf.feature_importances_)
    }

    results_rows = []
    explanations_list = []

    for i in range(len(featured_target)):
        pred_label = INT_TO_CLASS[int(preds_int[i])]
        prob_normal = float(probs[i, 0])
        prob_moderate = float(probs[i, 1])
        prob_high = float(probs[i, 2])
        elevated_risk_prob = round((prob_moderate + prob_high) * 100.0, 2)

        row_dict = {
            feat: float(X_imp[i, candidate_features.index(feat)])
            for feat in candidate_features
        }
        drivers, recommendation = explain_prediction(row_dict, global_imp, pred_label)

        results_rows.append(
            {
                "timestamp": (
                    str(cleaned["timestamp"].iloc[i])
                    if "timestamp" in cleaned.columns
                    else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ),
                "bandwidth_mbps": round(row_dict["bandwidth_mbps"], 2),
                "throughput_mbps": round(row_dict["throughput_mbps"], 2),
                "utilization_pct": round(row_dict["utilization_pct"], 2),
                "latency_ms": round(row_dict["latency_ms"], 2),
                "packet_loss_pct": round(row_dict["packet_loss_pct"], 3),
                "jitter_ms": round(row_dict["jitter_ms"], 2),
                "packet_rate_pps": int(round(row_dict["packet_rate_pps"])),
                "predicted_category": pred_label,
                "prob_normal_pct": round(prob_normal * 100.0, 2),
                "prob_moderate_pct": round(prob_moderate * 100.0, 2),
                "prob_high_pct": round(prob_high * 100.0, 2),
                "elevated_risk_prob_pct": elevated_risk_prob,
                "prediction_horizon": f"+{PREDICTION_HORIZON_MINUTES} min",
                "top_contributing_factors": "; ".join(
                    f"{d['display_name']} ({d['value']}, {d['status']})" for d in drivers[:3]
                ),
                "recommended_action": recommendation,
                "context_window_rows": used_history_rows if len(cleaned) == 1 else min(i, 5),
            }
        )
        explanations_list.append(
            {
                "row_index": i,
                "predicted_category": pred_label,
                "probabilities": {
                    "Normal": round(prob_normal * 100.0, 2),
                    "Moderate Risk": round(prob_moderate * 100.0, 2),
                    "High Risk": round(prob_high * 100.0, 2),
                },
                "elevated_risk_prob_pct": elevated_risk_prob,
                "prediction_horizon": f"+{PREDICTION_HORIZON_MINUTES} minutes",
                "drivers": drivers,
                "recommended_action": recommendation,
                "imputed_features": row_dict,
            }
        )

    return pd.DataFrame(results_rows), explanations_list, validation
