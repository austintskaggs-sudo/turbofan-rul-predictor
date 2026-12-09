import json
import math

import pytest
import torch

from turbofan.lstm import train_and_score


def test_lstm_trains_one_epoch_on_a_small_cpu_slice(tmp_path):
    metrics_path = tmp_path / "lstm_metrics.json"

    result = train_and_score(
        epochs=1,
        device=torch.device("cpu"),
        engine_limit=6,
        metrics_path=metrics_path,
    )

    assert result["device"] == "cpu"
    assert result["epochs_trained"] == 1
    assert set(result["train_engines"]).isdisjoint(result["val_engines"])
    assert len(result["train_engines"]) == 5
    assert len(result["val_engines"]) == 1
    assert math.isfinite(result["rmse"])
    assert math.isfinite(result["nasa_score"])

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["rmse"] == pytest.approx(result["rmse"])
    assert saved["nasa_score"] == pytest.approx(result["nasa_score"])
    assert saved["device"] == "cpu"
