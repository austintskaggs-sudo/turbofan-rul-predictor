"""Turn FD001 Transformer predictions into example maintenance actions."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from turbofan.lstm import RUL_CAP, predict, prepare_fd001, resolve_device
from turbofan.transformer import RemainingLifeTransformer, train_and_score

# Example cutoffs on adjusted remaining life, in cycles. Not real maintenance limits.
ACTION_CONFIG = {
    "remove now": 20,
    "schedule removal": 50,
}
DEFAULT_MODEL_PATH = Path("models") / "transformer.pt"
DEFAULT_REPORT_PATH = Path("results") / "advisor_report.json"
DEFAULT_CSV_PATH = Path("results") / "engine_predictions.csv"
CSV_FIELDS = [
    "engine_id",
    "predicted_rul",
    "true_rul",
    "error",
    "adjusted_rul",
    "action",
    "drivers",
]


def adjusted_rul(predicted, validation_rmse: float) -> float:
    """Pull the prediction earlier by the model's validation RMSE."""
    return float(predicted) - float(validation_rmse)


def assign_action(adjusted, config: dict = ACTION_CONFIG) -> str:
    if adjusted <= config["remove now"]:
        return "remove now"
    if adjusted <= config["schedule removal"]:
        return "schedule removal"
    return "monitor"


def healthy_baseline(frame, sensor_columns, n_cycles: int = 30) -> np.ndarray:
    """Mean scaled value of each sensor over the first 30 cycles of every training engine."""
    sensor_columns = list(sensor_columns)
    engine_means = []
    for _, group in frame.groupby("unit", sort=True):
        early = group.sort_values("cycle").head(n_cycles)
        engine_means.append(early[sensor_columns].mean().to_numpy(dtype=float))
    return np.mean(engine_means, axis=0)


def sensor_drivers(window, baseline, sensor_names, limit: int = 3) -> list[dict]:
    """Sensors in the last window farthest from the healthy baseline, in standard deviations."""
    drift = np.asarray(window, dtype=float).mean(axis=0) - np.asarray(baseline, dtype=float)
    order = np.argsort(-np.abs(drift))[:limit]
    return [
        {"sensor": sensor_names[int(index)], "drift_std": float(drift[index])}
        for index in order
    ]


def largest_late_predictions(records, limit: int = 5) -> list[dict]:
    late = [record for record in records if record["error"] > 0]
    late.sort(key=lambda record: record["error"], reverse=True)
    return late[:limit]


def build_engine_records(
    engine_ids,
    predicted,
    truth,
    test_windows,
    baseline,
    sensor_names,
    validation_rmse: float,
) -> list[dict]:
    records = []
    for index, engine_id in enumerate(engine_ids):
        predicted_rul = float(predicted[index])
        true_rul = float(truth[index])
        error = predicted_rul - true_rul
        adjusted = adjusted_rul(predicted_rul, validation_rmse)
        records.append(
            {
                "engine_id": int(engine_id),
                "predicted_rul": predicted_rul,
                "true_rul": true_rul,
                "error": error,
                "adjusted_rul": adjusted,
                "action": assign_action(adjusted),
                "drivers": sensor_drivers(test_windows[index], baseline, sensor_names),
            }
        )
    return records


def write_outputs(records, validation_rmse: float, report_path, csv_path) -> dict:
    report = {
        "validation_rmse": float(validation_rmse),
        "action_counts": {
            action: sum(record["action"] == action for record in records)
            for action in ("remove now", "schedule removal", "monitor")
        },
        "largest_late_predictions": largest_late_predictions(records),
        "engines": records,
    }
    report_path = Path(report_path)
    csv_path = Path(csv_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in records:
            drivers = "; ".join(
                f"{item['sensor']}:{item['drift_std']:.2f}" for item in record["drivers"]
            )
            writer.writerow(
                {
                    "engine_id": record["engine_id"],
                    "predicted_rul": record["predicted_rul"],
                    "true_rul": record["true_rul"],
                    "error": record["error"],
                    "adjusted_rul": record["adjusted_rul"],
                    "action": record["action"],
                    "drivers": drivers,
                }
            )
    return report


def format_summary(report: dict) -> str:
    lines = ["FD001 maintenance advisor"]
    for action in ("remove now", "schedule removal", "monitor"):
        lines.append(f"{action}: {report['action_counts'][action]}")
    lines.append("Largest late predictions:")
    for record in report["largest_late_predictions"]:
        lines.append(
            f"engine {record['engine_id']}: predicted {record['predicted_rul']:.2f}, "
            f"true {record['true_rul']:.2f}, error {record['error']:.2f}"
        )
    return "\n".join(lines)


def load_checkpoint(path, expected_features=None) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "feature_names" not in checkpoint:
        raise ValueError(
            "This checkpoint was saved before feature names were stored. "
            "Delete models/transformer.pt and rerun to retrain."
        )
    saved_features = list(checkpoint["feature_names"])
    if expected_features is not None and saved_features != list(expected_features):
        raise ValueError(
            "Saved Transformer feature names do not match this dataset: "
            f"{saved_features} != {list(expected_features)}"
        )
    return checkpoint


def ensure_checkpoint(
    model_path,
    epochs: int = 50,
    expected_features=None,
    data_dir: Path | str = "data",
) -> dict:
    model_path = Path(model_path)
    if not model_path.exists():
        train_and_score(epochs=epochs, data_dir=data_dir, save_model=model_path)
    return load_checkpoint(model_path, expected_features=expected_features)


def run_advisor(
    model_path=DEFAULT_MODEL_PATH,
    data_dir: Path | str = "data",
    epochs: int = 50,
    report_path=DEFAULT_REPORT_PATH,
    csv_path=DEFAULT_CSV_PATH,
) -> dict:
    prepared = prepare_fd001(data_dir)
    checkpoint = ensure_checkpoint(
        model_path,
        epochs,
        expected_features=prepared["feature_names"],
        data_dir=data_dir,
    )
    model = RemainingLifeTransformer(n_features=checkpoint["n_features"])
    model.load_state_dict(checkpoint["state_dict"])
    device = resolve_device(None)
    model = model.to(device)
    predicted = np.clip(predict(model, prepared["test_windows"], device), 0, RUL_CAP)
    baseline = healthy_baseline(prepared["scaled_train"], prepared["feature_names"])
    records = build_engine_records(
        prepared["unit_ids"],
        predicted,
        prepared["truth"],
        prepared["test_windows"],
        baseline,
        prepared["feature_names"],
        checkpoint["validation_rmse"],
    )
    return write_outputs(records, checkpoint["validation_rmse"], report_path, csv_path)


def main() -> None:
    report = run_advisor()
    print(format_summary(report))


if __name__ == "__main__":
    main()
