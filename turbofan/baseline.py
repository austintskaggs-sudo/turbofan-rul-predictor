"""XGBoost baseline for FD001 remaining useful life."""

from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from turbofan.download import ensure_fd001
from turbofan.metrics import nasa_score, rmse
from turbofan.preprocess import (
    add_capped_rul,
    apply_standardizer,
    drop_flat_sensors,
    fit_standardizer,
    load_cmapss_file,
    sliding_windows,
    summarize_windows,
)

WINDOW_SIZE = 30
RUL_CAP = 125


def last_windows(frame, feature_columns, window_size: int):
    prepared = frame.copy()
    prepared["rul"] = 0.0
    windows, _, units = sliding_windows(prepared, feature_columns, window_size)
    last_index = {}
    for index, unit_id in enumerate(units):
        last_index[unit_id] = index
    order = sorted(last_index)
    expected = sorted(prepared["unit"].unique())
    if order != expected:
        missing = [unit for unit in expected if unit not in last_index]
        raise ValueError(f"Engines shorter than {window_size} cycles: {missing}")
    return windows[[last_index[unit] for unit in order]], np.asarray(order)


def train_and_score(data_dir: Path | str = "data") -> dict:
    train_path, test_path, rul_path = ensure_fd001(data_dir)
    train = load_cmapss_file(train_path)
    test = load_cmapss_file(test_path)
    truth = np.loadtxt(rul_path)

    train, dropped = drop_flat_sensors(train)
    features = [column for column in train.columns if column.startswith("sensor_")]
    test = test.drop(columns=dropped)

    train = add_capped_rul(train, cap=RUL_CAP)
    scaler = fit_standardizer(train, features)
    train = apply_standardizer(train, scaler)
    test = apply_standardizer(test, scaler)

    windows, targets, _ = sliding_windows(train, features, WINDOW_SIZE)
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(summarize_windows(windows), targets)

    test_windows, unit_ids = last_windows(test, features, WINDOW_SIZE)
    if not np.array_equal(unit_ids, np.arange(1, len(truth) + 1)):
        raise ValueError("Test engine ids do not line up with RUL_FD001.txt")
    predicted = np.clip(model.predict(summarize_windows(test_windows)), 0, RUL_CAP)
    return {
        "rmse": rmse(truth, predicted),
        "nasa_score": nasa_score(truth, predicted),
        "dropped_sensors": dropped,
        "n_train_windows": int(len(targets)),
    }


def main() -> None:
    result = train_and_score()
    print("FD001 XGBoost baseline")
    print("Dropped flat sensors: " + ", ".join(result["dropped_sensors"]))
    print(f"Training windows: {result['n_train_windows']}")
    print(f"RMSE: {result['rmse']:.2f} cycles")
    print(f"NASA score: {result['nasa_score']:.2f}")


if __name__ == "__main__":
    main()
