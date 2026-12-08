"""
Dynamic Sampling Rate Adaptation for Fall Monitoring
====================================================

Standalone implementation of the main Fixed 10 Hz vs Adaptive v2 experiment.

Dataset expected:
    SisFall_dataset/
        SA01/
            D...txt
            F...txt
        ...
        SE06/
            D...txt
            F...txt

Run:
    python adaptive_fall_detection.py --dataset "path/to/SisFall_dataset"

Optional:
    python adaptive_fall_detection.py --dataset "path/to/SisFall_dataset" --output results

This script reproduces the main workflow in the research notebook:
data loading, fixed/adaptive sampling, feature extraction, and 24-fold
Leave-One-Subject-Out (LOSO) Random Forest evaluation.

Note: Adaptive sampling is an offline replay simulation on recordings
originally sampled at 200 Hz. It does not switch a physical sensor's rate.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# -------------------- EXPERIMENT PARAMETERS --------------------

ORIGINAL_FS = 200

FIXED_FS = 10
FIXED_STEP = ORIGINAL_FS // FIXED_FS

LOW_FS = 10
MEDIUM_FS = 50
HIGH_FS = 200

TAU = 0.05
T_MED = 1500
T_HIGH = 4000
MEDIUM_HOLD = 0.5
HIGH_HOLD = 1.5

FEATURE_COLUMNS = [
    "acc1_mag_mean", "acc1_mag_std",
    "acc1_mag_min", "acc1_mag_max",
    "gyro_mag_mean", "gyro_mag_std",
    "gyro_mag_min", "gyro_mag_max",
    "acc2_mag_mean", "acc2_mag_std",
    "acc2_mag_min", "acc2_mag_max",
]


# -------------------- DATASET DISCOVERY --------------------

def discover_dataset(dataset_path):
    """Find SisFall ADL and Fall recordings in subject folders."""
    subjects = []
    recordings = []

    for subject_dir in sorted(dataset_path.iterdir()):
        if not subject_dir.is_dir():
            continue

        if not subject_dir.name.startswith(("SA", "SE")):
            continue

        subjects.append(subject_dir.name)

        for file_path in sorted(subject_dir.glob("*.txt")):
            filename = file_path.name.upper()

            if filename.startswith("D"):
                activity = "ADL"
            elif filename.startswith("F"):
                activity = "Fall"
            else:
                continue

            recordings.append({
                "Subject": subject_dir.name,
                "File": file_path.name,
                "Activity": activity,
                "Path": str(file_path),
            })

    dataset_df = pd.DataFrame(recordings)

    if dataset_df.empty:
        raise RuntimeError(
            "No SisFall recordings found. Check the dataset folder structure."
        )

    return subjects, dataset_df


# -------------------- DATA LOADING --------------------

def load_sisfall_recording(file_path):
    """Load and validate one nine-channel SisFall recording."""
    data = pd.read_csv(
        file_path,
        header=None,
        sep=",",
        dtype=str,
        skipinitialspace=True,
    )

    # Remove trailing semicolons and whitespace.
    data = data.apply(lambda col: col.str.strip().str.rstrip(";"))
    data = data.apply(pd.to_numeric, errors="coerce")

    if data.shape[1] != 9:
        raise ValueError(
            f"Expected 9 columns, got {data.shape[1]} in {file_path}"
        )

    if data.isna().any().any():
        raise ValueError(f"Missing or non-numeric values in {file_path}")

    data.columns = [
        "acc1_x", "acc1_y", "acc1_z",
        "gyro_x", "gyro_y", "gyro_z",
        "acc2_x", "acc2_y", "acc2_z",
    ]

    if data.empty:
        raise ValueError(f"Empty recording: {file_path}")

    return data


# -------------------- SENSOR MAGNITUDES --------------------

def calculate_sensor_magnitudes(data):
    """Calculate magnitude for each three-axis sensor."""
    result = data.copy()

    result["acc1_mag"] = np.sqrt(
        result["acc1_x"] ** 2
        + result["acc1_y"] ** 2
        + result["acc1_z"] ** 2
    )

    result["gyro_mag"] = np.sqrt(
        result["gyro_x"] ** 2
        + result["gyro_y"] ** 2
        + result["gyro_z"] ** 2
    )

    result["acc2_mag"] = np.sqrt(
        result["acc2_x"] ** 2
        + result["acc2_y"] ** 2
        + result["acc2_z"] ** 2
    )

    return result


# -------------------- FIXED 10 HZ SAMPLING --------------------

def fixed_sampling(data):
    """Retain every twentieth sample to obtain 10 Hz from 200 Hz."""
    sampled_data = data.iloc[::FIXED_STEP].copy()
    return sampled_data.reset_index(drop=True)


# -------------------- ADAPTIVE V2 SAMPLING --------------------

def adaptive_v2_sampling(data):
    """
    Select 10, 50, or 200 Hz using smoothed acceleration change rate.

    The implementation follows the Adaptive v2 controller in the notebook.
    """
    data = data.reset_index(drop=True)

    n = len(data)
    if n == 0:
        raise ValueError("Cannot adaptively sample an empty recording.")

    dt = 1 / ORIGINAL_FS

    magnitude = np.sqrt(
        data["acc1_x"] ** 2
        + data["acc1_y"] ** 2
        + data["acc1_z"] ** 2
    ).to_numpy()

    smoothed = np.zeros(n)
    change_rate = np.zeros(n)
    smoothed[0] = magnitude[0]

    alpha = 1 - np.exp(-dt / TAU)

    for i in range(1, n):
        smoothed[i] = (
            alpha * magnitude[i]
            + (1 - alpha) * smoothed[i - 1]
        )
        change_rate[i] = abs(
            smoothed[i] - smoothed[i - 1]
        ) / dt

    medium_until = 0.0
    high_until = 0.0

    sampling_rates = np.full(n, LOW_FS, dtype=int)
    selected_indices = [0]
    phase = 0.0

    for i in range(1, n):
        current_time = i * dt
        q = change_rate[i]

        if q >= T_HIGH:
            high_until = max(
                high_until, current_time + HIGH_HOLD
            )
        elif q >= T_MED:
            medium_until = max(
                medium_until, current_time + MEDIUM_HOLD
            )

        if current_time < high_until:
            current_rate = HIGH_FS
        elif current_time < medium_until:
            current_rate = MEDIUM_FS
        else:
            current_rate = LOW_FS

        sampling_rates[i] = current_rate

        phase += current_rate / ORIGINAL_FS
        if phase >= 1.0:
            selected_indices.append(i)
            phase -= 1.0

    sampled_data = data.iloc[selected_indices].copy()
    sampled_data = sampled_data.reset_index(drop=True)

    diagnostics = pd.DataFrame({
        "magnitude": magnitude,
        "smoothed_magnitude": smoothed,
        "change_rate": change_rate,
        "sampling_rate": sampling_rates,
    })

    return sampled_data, diagnostics, selected_indices


# -------------------- FEATURE EXTRACTION --------------------

def extract_sampled_features(sampled_data):
    """Extract 12 statistical features from the three sensor magnitudes."""
    magnitude_data = calculate_sensor_magnitudes(sampled_data)

    magnitude_columns = ["acc1_mag", "gyro_mag", "acc2_mag"]
    features = {}

    for column in magnitude_columns:
        features[f"{column}_mean"] = magnitude_data[column].mean()
        # Population standard deviation, as used in the notebook.
        features[f"{column}_std"] = magnitude_data[column].std(ddof=0)
        features[f"{column}_min"] = magnitude_data[column].min()
        features[f"{column}_max"] = magnitude_data[column].max()

    return features


# -------------------- BUILD FEATURE DATASETS --------------------

def build_feature_datasets(dataset_df, output_dir):
    """Build aligned feature tables for Fixed 10 Hz and Adaptive v2."""
    class_counts = dataset_df.groupby("Subject")["Activity"].nunique()
    eligible_subjects = sorted(
        class_counts[class_counts == 2].index.tolist()
    )

    experiment_df = dataset_df[
        dataset_df["Subject"].isin(eligible_subjects)
    ].reset_index(drop=True)

    print(f"\nEligible subjects: {len(eligible_subjects)}")
    print(f"Total recordings selected: {len(experiment_df)}")

    fixed_rows = []
    adaptive_rows = []
    errors = []
    start_time = time.time()

    for i, record in experiment_df.iterrows():
        try:
            original_data = load_sisfall_recording(record["Path"])

            fixed_data = fixed_sampling(original_data)
            fixed_features = extract_sampled_features(fixed_data)

            adaptive_data, _, _ = adaptive_v2_sampling(original_data)
            adaptive_features = extract_sampled_features(adaptive_data)

            common_metadata = {
                "Subject": record["Subject"],
                "File": record["File"],
                "Activity": record["Activity"],
                "Label": 1 if record["Activity"] == "Fall" else 0,
                "Original_Samples": len(original_data),
            }

            fixed_rows.append({
                **common_metadata,
                "Retained_Samples": len(fixed_data),
                "Reduction_Percent": (
                    1 - len(fixed_data) / len(original_data)
                ) * 100,
                **fixed_features,
            })

            adaptive_rows.append({
                **common_metadata,
                "Retained_Samples": len(adaptive_data),
                "Reduction_Percent": (
                    1 - len(adaptive_data) / len(original_data)
                ) * 100,
                **adaptive_features,
            })

        except Exception as exc:
            errors.append({
                "File": record["File"],
                "Subject": record["Subject"],
                "Error": str(exc),
            })

        if (i + 1) % 100 == 0 or (i + 1) == len(experiment_df):
            print(
                f"Processed {i + 1}/{len(experiment_df)} | "
                f"Successful: {len(fixed_rows)} | Errors: {len(errors)}"
            )

    fixed_df = pd.DataFrame(fixed_rows)
    adaptive_df = pd.DataFrame(adaptive_rows)
    errors_df = pd.DataFrame(errors)

    if fixed_df.empty or adaptive_df.empty:
        raise RuntimeError("Feature extraction produced no usable recordings.")

    # Save feature tables and processing errors.
    fixed_df.to_csv(output_dir / "fixed_features.csv", index=False)
    adaptive_df.to_csv(output_dir / "adaptive_features.csv", index=False)
    errors_df.to_csv(output_dir / "processing_errors.csv", index=False)

    # Basic data-quality checks.
    key_columns = ["Subject", "File", "Activity", "Label"]
    fixed_keys = set(map(tuple, fixed_df[key_columns].to_numpy()))
    adaptive_keys = set(map(tuple, adaptive_df[key_columns].to_numpy()))

    if fixed_keys != adaptive_keys:
        raise RuntimeError("Fixed and adaptive feature rows are not aligned.")

    for name, frame in [("Fixed", fixed_df), ("Adaptive", adaptive_df)]:
        feature_values = frame[FEATURE_COLUMNS].to_numpy()
        if not np.isfinite(feature_values).all():
            raise RuntimeError(f"{name} feature table contains invalid values.")

    print("\nFeature extraction completed.")
    print("Successful recordings:", len(fixed_df))
    print("Failed recordings:", len(errors_df))
    print("Elapsed minutes:", round((time.time() - start_time) / 60, 2))
    print(
        "Mean sample-count reduction - Fixed:",
        round(fixed_df["Reduction_Percent"].mean(), 2), "%",
    )
    print(
        "Mean sample-count reduction - Adaptive:",
        round(adaptive_df["Reduction_Percent"].mean(), 2), "%",
    )

    return fixed_df, adaptive_df


# -------------------- 24-FOLD LOSO EVALUATION --------------------

def run_loso_evaluation(feature_df, policy_name, output_dir):
    """Evaluate one sampling policy using subject-wise LOSO validation."""
    subjects = sorted(feature_df["Subject"].unique())

    all_predictions = []
    subject_results = []

    for fold, test_subject in enumerate(subjects, start=1):
        train_df = feature_df[feature_df["Subject"] != test_subject]
        test_df = feature_df[feature_df["Subject"] == test_subject]

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["Label"]
        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df["Label"]

        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        subject_results.append({
            "Subject": test_subject,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(y_test, predictions, zero_division=0),
        })

        fold_predictions = test_df[
            ["Subject", "File", "Activity", "Label"]
        ].copy()
        fold_predictions["Prediction"] = predictions
        fold_predictions["Policy"] = policy_name
        all_predictions.append(fold_predictions)

        print(
            f"{policy_name} | Fold {fold:02d}/{len(subjects)} | "
            f"Test subject: {test_subject} | "
            f"Accuracy: {subject_results[-1]['Accuracy']:.4f} | "
            f"F1: {subject_results[-1]['F1']:.4f}"
        )

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    subject_metrics_df = pd.DataFrame(subject_results)

    y_true = predictions_df["Label"]
    y_pred = predictions_df["Prediction"]

    pooled_metrics = {
        "Policy": policy_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }

    print(f"\n========== {policy_name} POOLED RESULTS ==========")
    print(pd.Series(pooled_metrics))
    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["ADL", "Fall"],
        zero_division=0,
    ))

    safe_name = policy_name.lower().replace(" ", "_")
    predictions_df.to_csv(
        output_dir / f"{safe_name}_predictions.csv", index=False
    )
    subject_metrics_df.to_csv(
        output_dir / f"{safe_name}_subject_metrics.csv", index=False
    )

    return pooled_metrics, subject_metrics_df, predictions_df


# -------------------- MAIN PROGRAM --------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare Fixed 10 Hz and Adaptive v2 fall monitoring."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the root SisFall_dataset directory.",
    )
    parser.add_argument(
        "--output",
        default="results",
        help="Folder where CSV results will be saved (default: results).",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset).expanduser()
    output_dir = Path(args.output).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists() or not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_path}"
        )

    print("========== DATASET DISCOVERY ==========")
    subjects, dataset_df = discover_dataset(dataset_path)
    print("Total subjects found:", len(subjects))
    print("Total recordings found:", len(dataset_df))
    print("\nActivity distribution:")
    print(dataset_df["Activity"].value_counts())

    fixed_df, adaptive_df = build_feature_datasets(
        dataset_df, output_dir
    )

    print("\n========== FIXED 10 HZ EVALUATION ==========")
    fixed_pooled, fixed_subject_metrics, _ = run_loso_evaluation(
        fixed_df, "Fixed 10 Hz", output_dir
    )

    print("\n========== ADAPTIVE V2 EVALUATION ==========")
    adaptive_pooled, adaptive_subject_metrics, _ = run_loso_evaluation(
        adaptive_df, "Adaptive v2", output_dir
    )

    comparison_df = pd.DataFrame([fixed_pooled, adaptive_pooled])
    comparison_df.to_csv(
        output_dir / "pooled_performance_comparison.csv", index=False
    )

    subject_comparison = pd.DataFrame({
        "Fixed 10 Hz": fixed_subject_metrics[
            ["Accuracy", "Precision", "Recall", "F1"]
        ].mean(),
        "Adaptive v2": adaptive_subject_metrics[
            ["Accuracy", "Precision", "Recall", "F1"]
        ].mean(),
    })
    subject_comparison.to_csv(
        output_dir / "mean_subject_wise_comparison.csv"
    )

    print("\n========== FINAL POOLED COMPARISON ==========")
    print(comparison_df.round(4).to_string(index=False))
    print("\nMean subject-wise performance:")
    print(subject_comparison.round(4))

    print(f"\nAll result files saved in: {output_dir.resolve()}")
    print(
        "\nReminder: sample-count reduction is an efficiency proxy; "
        "it is not a direct measurement of energy or battery consumption."
    )


if __name__ == "__main__":
    main()
