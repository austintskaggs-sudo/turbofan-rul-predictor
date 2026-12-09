import csv
import json

import numpy as np
import pandas as pd
import pytest
import torch

from turbofan.advisor import (
    ACTION_CONFIG,
    adjusted_rul,
    assign_action,
    healthy_baseline,
    load_checkpoint,
    sensor_drivers,
    write_outputs,
)
from turbofan.transformer import RemainingLifeTransformer, save_checkpoint


def test_action_thresholds_follow_the_config():
    assert ACTION_CONFIG == {"remove now": 20, "schedule removal": 50}
    assert assign_action(20) == "remove now"
    assert assign_action(0) == "remove now"
    assert assign_action(-3) == "remove now"
    assert assign_action(20.1) == "schedule removal"
    assert assign_action(50) == "schedule removal"
    assert assign_action(50.1) == "monitor"


def test_safety_margin_subtracts_validation_rmse():
    assert adjusted_rul(40, 13.16) == pytest.approx(26.84)


def test_driver_ranking_uses_drift_from_the_healthy_baseline():
    sensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_7"]
    rows = []
    for unit, early in ((1, [0.0, 0.0, 0.0, 0.0]), (2, [0.0, 2.0, 0.0, 4.0])):
        for cycle in range(1, 31):
            rows.append({"unit": unit, "cycle": cycle, **dict(zip(sensors, early))})
    rows.append({"unit": 1, "cycle": 31, **dict(zip(sensors, [50.0, 50.0, 50.0, 50.0]))})
    baseline = healthy_baseline(pd.DataFrame(rows), sensors)

    assert baseline.tolist() == pytest.approx([0.0, 1.0, 0.0, 2.0])

    window = np.tile(np.array([0.2, 1.5, 5.0, -1.0]), (30, 1))
    drivers = sensor_drivers(window, baseline, sensors)

    assert [item["sensor"] for item in drivers] == ["sensor_4", "sensor_7", "sensor_3"]
    assert [item["drift_std"] for item in drivers] == pytest.approx([5.0, -3.0, 0.5])


def test_output_files_include_the_engine_fields(tmp_path):
    records = [
        {
            "engine_id": engine_id,
            "predicted_rul": 40.0 + engine_id,
            "true_rul": 10.0,
            "error": 30.0 + engine_id,
            "adjusted_rul": 20.0 + engine_id,
            "action": "schedule removal",
            "drivers": [
                {"sensor": "sensor_11", "drift_std": 1.5},
                {"sensor": "sensor_4", "drift_std": -0.8},
                {"sensor": "sensor_15", "drift_std": 0.4},
            ],
        }
        for engine_id in range(1, 7)
    ]
    report_path = tmp_path / "advisor_report.json"
    csv_path = tmp_path / "engine_predictions.csv"

    write_outputs(records, validation_rmse=13.16, report_path=report_path, csv_path=csv_path)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    engine = report["engines"][0]
    assert set(engine) == {
        "engine_id",
        "predicted_rul",
        "true_rul",
        "error",
        "adjusted_rul",
        "action",
        "drivers",
    }
    assert engine["error"] == pytest.approx(engine["predicted_rul"] - engine["true_rul"])
    late_ids = [item["engine_id"] for item in report["largest_late_predictions"]]
    assert late_ids == [6, 5, 4, 3, 2]

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == [
        "engine_id",
        "predicted_rul",
        "true_rul",
        "error",
        "adjusted_rul",
        "action",
        "drivers",
    ]
    assert rows[0]["engine_id"] == "1"


def test_checkpoint_roundtrip_keeps_validation_rmse_and_feature_names(tmp_path):
    path = tmp_path / "tiny.pt"
    save_checkpoint(
        RemainingLifeTransformer(2),
        path,
        n_features=2,
        validation_rmse=13.16,
        feature_names=["sensor_2", "sensor_3"],
    )

    loaded = load_checkpoint(path)

    assert loaded["validation_rmse"] == pytest.approx(13.16)
    assert loaded["feature_names"] == ["sensor_2", "sensor_3"]
    with pytest.raises(ValueError, match="feature names"):
        load_checkpoint(path, expected_features=["sensor_2", "sensor_4"])


def test_old_checkpoint_without_feature_names_asks_for_a_retrain(tmp_path):
    path = tmp_path / "old.pt"
    model = RemainingLifeTransformer(2)
    torch.save(
        {
            "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "n_features": 2,
            "validation_rmse": 13.16,
        },
        path,
    )

    with pytest.raises(
        ValueError,
        match="This checkpoint was saved before feature names were stored. "
        "Delete models/transformer.pt and rerun to retrain.",
    ):
        load_checkpoint(path)

