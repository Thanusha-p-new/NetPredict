"""CLI entrypoint to generate dataset, train Random Forest model, and print evaluation metrics."""

from __future__ import annotations

import json
from netpredict.data_generator import save_datasets
from netpredict.ml_pipeline import train_and_evaluate_model


def main() -> None:
    dataset_path, sample_path = save_datasets()
    print(f"Generated dataset: {dataset_path}")
    print(f"Generated sample upload CSV: {sample_path}")

    metadata = train_and_evaluate_model(dataset_path=dataset_path)
    print("\n=== NetPredict Model Training & Evaluation Summary ===")
    print(f"Model Type      : {metadata['model_type']}")
    print(f"Horizon         : +{metadata['prediction_horizon_minutes']} minutes")
    print(f"Split Strategy  : {metadata['split_strategy']}")
    print(
        f"Sample Counts   : train={metadata['train_samples']}, "
        f"calib={metadata['calibration_samples']}, test={metadata['test_samples']}"
    )
    print(f"Selected Feats  : {metadata['selected_features']}")
    print(f"Test Metrics    : {json.dumps(metadata['metrics'], indent=2)}")
    print(f"Confusion Matrix: {metadata['confusion_matrix']}")


if __name__ == "__main__":
    main()
