import json
import math

import numpy as np
import pytest
import torch

from turbofan.transformer import RemainingLifeTransformer, train_on_arrays


def test_transformer_output_shape_is_one_value_per_window():
    model = RemainingLifeTransformer(n_features=15)
    windows = torch.zeros(8, 30, 15)

    output = model(windows)

    assert output.shape == (8,)


def test_transformer_trains_one_epoch_on_tiny_data(tmp_path):
    generator = np.random.default_rng(0)
    windows = generator.normal(size=(12, 30, 4)).astype(np.float32)
    targets = np.linspace(10, 80, 12)
    train_mask = np.array([True] * 8 + [False] * 4)
    metrics_path = tmp_path / "transformer_metrics.json"

    result = train_on_arrays(
        windows=windows,
        targets=targets,
        train_mask=train_mask,
        val_mask=~train_mask,
        test_windows=windows[:3],
        truth=targets[:3],
        epochs=1,
        device=torch.device("cpu"),
        metrics_path=metrics_path,
    )

    assert result["device"] == "cpu"
    assert result["epochs_trained"] == 1
    assert math.isfinite(result["rmse"])
    assert math.isfinite(result["nasa_score"])
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["rmse"] == pytest.approx(result["rmse"])
    assert saved["nasa_score"] == pytest.approx(result["nasa_score"])
    assert saved["device"] == "cpu"
