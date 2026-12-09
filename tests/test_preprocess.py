import numpy as np
import pandas as pd
import pytest

from turbofan.preprocess import (
    add_capped_rul,
    apply_standardizer,
    drop_flat_sensors,
    fit_standardizer,
    load_cmapss_file,
    sliding_windows,
    summarize_windows,
)


def test_load_cmapss_file_names_all_26_columns(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text(" ".join(["1", "2"] + ["0.5"] * 24) + "\n")

    frame = load_cmapss_file(path)

    assert list(frame.columns[:5]) == [
        "unit",
        "cycle",
        "setting_1",
        "setting_2",
        "setting_3",
    ]
    assert list(frame.columns[-2:]) == ["sensor_20", "sensor_21"]
    assert frame.shape == (1, 26)
    assert frame.loc[0, "unit"] == 1
    assert frame.loc[0, "cycle"] == 2


def test_drop_flat_sensors_removes_only_constant_columns():
    frame = pd.DataFrame(
        {
            "sensor_1": [1.0, 1.0, 1.0],
            "sensor_2": [0.0, 1.0, 2.0],
            "sensor_5": [4.0, 4.0, 4.0],
        }
    )

    kept, dropped = drop_flat_sensors(frame)

    assert dropped == ["sensor_1", "sensor_5"]
    assert list(kept.columns) == ["sensor_2"]


def test_rul_is_capped_at_125_per_engine():
    frame = pd.DataFrame(
        {
            "unit": [1, 1, 1, 2, 2],
            "cycle": [1, 80, 150, 1, 10],
        }
    )

    labeled = add_capped_rul(frame, cap=125)

    assert labeled["rul"].tolist() == [125, 70, 0, 9, 0]


def test_standardizer_uses_training_mean_and_scale():
    train = pd.DataFrame({"sensor_2": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"sensor_2": [2.0]})
    scaler = fit_standardizer(train, ["sensor_2"])
    scaled_train = apply_standardizer(train, scaler)
    scaled_test = apply_standardizer(test, scaler)
    scale = float(np.std([1.0, 2.0, 3.0], ddof=0))

    assert scaled_test.loc[0, "sensor_2"] == pytest.approx(0.0)
    assert scaled_test.loc[0, "sensor_2"] == pytest.approx((2.0 - 2.0) / scale)
    assert scaled_train["sensor_2"].mean() == pytest.approx(0.0)
    assert float(np.std(scaled_train["sensor_2"], ddof=0)) == pytest.approx(1.0)


def test_sliding_windows_stay_inside_each_engine():
    frame = pd.DataFrame(
        {
            "unit": [1, 1, 1, 2, 2, 2, 2],
            "cycle": [1, 2, 3, 1, 2, 3, 4],
            "sensor_2": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0],
            "rul": [2, 1, 0, 3, 2, 1, 0],
        }
    )

    windows, targets, units = sliding_windows(frame, ["sensor_2"], window_size=3)

    assert windows.shape == (3, 3, 1)
    assert targets.tolist() == [0, 1, 0]
    assert units.tolist() == [1, 2, 2]
    assert windows[0, :, 0].tolist() == [1.0, 2.0, 3.0]
    assert windows[1, :, 0].tolist() == [10.0, 20.0, 30.0]


def test_short_engine_does_not_produce_a_window():
    frame = pd.DataFrame(
        {
            "unit": [1, 1],
            "cycle": [1, 2],
            "sensor_2": [1.0, 2.0],
            "rul": [1, 0],
        }
    )

    windows, targets, units = sliding_windows(frame, ["sensor_2"], window_size=3)

    assert windows.shape == (0, 3, 1)
    assert targets.tolist() == []
    assert units.tolist() == []


def test_window_summary_stacks_last_mean_and_std():
    windows = np.array(
        [
            [[1.0, 10.0], [3.0, 30.0]],
        ]
    )

    features = summarize_windows(windows)

    assert features.shape == (1, 6)
    assert features[0].tolist() == pytest.approx([3.0, 30.0, 2.0, 20.0, 1.0, 10.0])
