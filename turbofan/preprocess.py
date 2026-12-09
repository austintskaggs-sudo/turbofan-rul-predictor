"""Load FD001 and turn engine cycles into model windows."""

from pathlib import Path

import numpy as np
import pandas as pd

COLUMN_NAMES = (
    ["unit", "cycle"]
    + [f"setting_{index}" for index in range(1, 4)]
    + [f"sensor_{index}" for index in range(1, 22)]
)


def load_cmapss_file(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES)


def drop_flat_sensors(frame: pd.DataFrame, threshold: float = 1e-8):
    sensor_columns = [column for column in frame.columns if column.startswith("sensor_")]
    dropped = [
        column
        for column in sensor_columns
        if float(frame[column].std(ddof=0)) <= threshold
    ]
    return frame.drop(columns=dropped), dropped


def add_capped_rul(frame: pd.DataFrame, cap: int = 125) -> pd.DataFrame:
    labeled = frame.copy()
    life = labeled.groupby("unit")["cycle"].transform("max")
    labeled["rul"] = (life - labeled["cycle"]).clip(upper=cap)
    return labeled


def fit_standardizer(frame: pd.DataFrame, columns) -> dict:
    columns = list(columns)
    return {
        "columns": columns,
        "mean": frame[columns].mean().to_dict(),
        "scale": frame[columns].std(ddof=0).to_dict(),
    }


def apply_standardizer(frame: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    scaled = frame.copy()
    for column in scaler["columns"]:
        scale = scaler["scale"][column] or 1.0
        scaled[column] = (scaled[column] - scaler["mean"][column]) / scale
    return scaled


def sliding_windows(frame: pd.DataFrame, feature_columns, window_size: int):
    feature_columns = list(feature_columns)
    sequences = []
    targets = []
    units = []
    ordered = frame.sort_values(["unit", "cycle"])
    for unit_id, group in ordered.groupby("unit", sort=True):
        if len(group) < window_size:
            continue
        values = group[feature_columns].to_numpy(dtype=float)
        rul = group["rul"].to_numpy(dtype=float)
        for end in range(window_size, len(group) + 1):
            sequences.append(values[end - window_size : end])
            targets.append(rul[end - 1])
            units.append(unit_id)
    if not sequences:
        empty = np.empty((0, window_size, len(feature_columns)))
        return empty, np.empty((0,)), np.empty((0,))
    return (
        np.stack(sequences),
        np.asarray(targets, dtype=float),
        np.asarray(units),
    )


def summarize_windows(windows: np.ndarray) -> np.ndarray:
    last = windows[:, -1, :]
    mean = windows.mean(axis=1)
    std = windows.std(axis=1)
    return np.concatenate([last, mean, std], axis=1)
