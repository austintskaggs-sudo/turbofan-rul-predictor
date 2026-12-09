"""LSTM remaining-useful-life model for the FD001 engines."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# WINDOW_SIZE is 30 cycles and RUL_CAP is 125, the same values the baseline uses.
from turbofan.baseline import RUL_CAP, WINDOW_SIZE, last_windows
from turbofan.download import ensure_fd001
from turbofan.metrics import nasa_score, rmse
from turbofan.preprocess import (
    add_capped_rul,
    apply_standardizer,
    drop_flat_sensors,
    fit_standardizer,
    load_cmapss_file,
    sliding_windows,
)

# Fixes Python, NumPy, and PyTorch draw order so a second run can match the first.
SEED = 42
# Share of training engines kept aside for early stopping. The split is by
# engine id: every window from an engine stays on the same side.
VAL_FRACTION = 0.2
# Width of the LSTM memory. Each cycle is compressed into this many numbers.
HIDDEN_SIZE = 64
# Two stacked LSTMs. The second one reads the first one's sequence.
NUM_LAYERS = 2
# Fraction of values dropped between the two LSTM layers. PyTorch ignores this
# when there is only one layer, which is why the stack has two.
DROPOUT = 0.2
# Adam step size. 0.001 is large enough to learn and small enough not to bounce.
LEARNING_RATE = 1e-3
# Windows per weight update.
BATCH_SIZE = 128
# Stop after this many epochs with no improvement in validation RMSE,
# then put the best weights back.
PATIENCE = 10
DEFAULT_METRICS_PATH = Path("results") / "lstm_metrics.json"


class RemainingLifeLstm(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        # Reads the window one cycle at a time. input_size is the number of
        # kept sensors at that cycle. batch_first means the tensor is
        # (engines-in-batch, cycles, sensors) rather than cycles first.
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT,
        )
        # Turns the memory after the last cycle into one remaining-life number.
        # Earlier cycles are already folded into that memory.
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, cycles: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(cycles)
        last_cycle = sequence[:, -1, :]
        return self.head(last_cycle).squeeze(-1)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ask cuDNN for the repeatable algorithm when a GPU is present.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device) -> torch.device:
    if device is not None:
        return torch.device(device)
    # Train on the GPU when this machine has one, and on the CPU otherwise.
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def split_engine_ids(unit_ids, val_fraction: float, seed: int):
    engines = np.array(sorted({int(unit) for unit in unit_ids}))
    rng = np.random.default_rng(seed)
    rng.shuffle(engines)
    n_val = int(round(len(engines) * val_fraction))
    n_val = min(max(n_val, 1), len(engines) - 1)
    val_ids = {int(unit) for unit in engines[:n_val]}
    train_ids = {int(unit) for unit in engines[n_val:]}
    return train_ids, val_ids


def make_loader(windows, targets, shuffle: bool) -> DataLoader:
    features = torch.as_tensor(np.ascontiguousarray(windows), dtype=torch.float32)
    labels = torch.as_tensor(np.ascontiguousarray(targets), dtype=torch.float32)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        TensorDataset(features, labels),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        # num_workers stays 0 so Windows does not spawn extra processes.
        num_workers=0,
        generator=generator if shuffle else None,
    )


def predict(model: nn.Module, windows, device: torch.device) -> np.ndarray:
    model.eval()
    features = torch.as_tensor(np.ascontiguousarray(windows), dtype=torch.float32)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(features), BATCH_SIZE):
            batch = features[start : start + BATCH_SIZE].to(device)
            predictions.append(model(batch).cpu())
    return torch.cat(predictions).numpy()


def write_metrics(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rmse": result["rmse"],
        "nasa_score": result["nasa_score"],
        "validation_rmse": result["validation_rmse"],
        "epochs_trained": result["epochs_trained"],
        "best_epoch": result["best_epoch"],
        "device": result["device"],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def prepare_fd001(data_dir: Path | str = "data", engine_limit: int | None = None) -> dict:
    """Build the FD001 windows the sequence models train and score on."""
    train_path, test_path, rul_path = ensure_fd001(data_dir)
    train = load_cmapss_file(train_path)
    test = load_cmapss_file(test_path)
    truth = np.loadtxt(rul_path)

    if engine_limit is not None:
        keep = sorted({int(unit) for unit in train["unit"].unique()})[:engine_limit]
        train = train[train["unit"].isin(keep)].copy()

    # Flat sensors are chosen from the training engines only, same as the baseline.
    train, dropped = drop_flat_sensors(train)
    features = [column for column in train.columns if column.startswith("sensor_")]
    test = test.drop(columns=[column for column in dropped if column in test.columns])

    # Cap remaining life at 125, then scale sensors with the training-file mean
    # and standard deviation. Test cycles use that scaler and do not change it.
    train = add_capped_rul(train, cap=RUL_CAP)
    scaler = fit_standardizer(train, features)
    train = apply_standardizer(train, scaler)
    test = apply_standardizer(test, scaler)

    windows, targets, units = sliding_windows(train, features, WINDOW_SIZE)
    train_ids, val_ids = split_engine_ids(train["unit"].to_numpy(), VAL_FRACTION, SEED)
    train_mask = np.isin(units, list(train_ids))
    val_mask = np.isin(units, list(val_ids))
    if not train_mask.any() or not val_mask.any():
        raise ValueError("The engine split left one side of the data empty.")

    # One window per test engine: the last 30 cycles, in engine-id order.
    test_windows, unit_ids = last_windows(test, features, WINDOW_SIZE)
    if not np.array_equal(unit_ids, np.arange(1, len(truth) + 1)):
        raise ValueError("Test engine ids do not line up with RUL_FD001.txt")
    return {
        "windows": windows,
        "targets": targets,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_windows": test_windows,
        "truth": truth,
        "dropped_sensors": dropped,
        "n_features": len(features),
        "feature_names": features,
        "scaled_train": train,
        "unit_ids": unit_ids,
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
    }


def fit_early_stopping(model, prepared: dict, epochs: int, device, metrics_path) -> dict:
    """Train until validation RMSE stalls, restore the best weights, score the test set once."""
    device = resolve_device(device)
    model = model.to(device)
    windows = prepared["windows"]
    targets = prepared["targets"]
    train_mask = prepared["train_mask"]
    val_mask = prepared["val_mask"]
    # MSE trains the network. RMSE, used for stopping and the final score,
    # is the square root of that same average squared error.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(windows[train_mask], targets[train_mask], shuffle=True)

    best_rmse = float("inf")
    best_state = None
    best_epoch = 0
    epochs_trained = 0
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_windows, batch_targets in train_loader:
            batch_windows = batch_windows.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_windows), batch_targets)
            loss.backward()
            optimizer.step()

        val_prediction = np.clip(predict(model, windows[val_mask], device), 0, RUL_CAP)
        val_rmse = rmse(targets[val_mask], val_prediction)
        epochs_trained = epoch
        print(f"Epoch {epoch}: validation RMSE {val_rmse:.2f} cycles")
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break

    model.load_state_dict(best_state)
    # Predictions are clipped to the 0–125 training range. The test set is scored once.
    predicted = np.clip(predict(model, prepared["test_windows"], device), 0, RUL_CAP)
    result = {
        "rmse": rmse(prepared["truth"], predicted),
        "nasa_score": nasa_score(prepared["truth"], predicted),
        "validation_rmse": best_rmse,
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "device": str(device),
        "dropped_sensors": prepared["dropped_sensors"],
        "n_train_windows": int(np.asarray(train_mask).sum()),
        "train_engines": list(prepared["train_ids"]),
        "val_engines": list(prepared["val_ids"]),
    }
    write_metrics(Path(metrics_path), result)
    return result


def train_and_score(
    epochs: int,
    data_dir: Path | str = "data",
    device=None,
    engine_limit: int | None = None,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
) -> dict:
    set_seed(SEED)
    device = resolve_device(device)
    prepared = prepare_fd001(data_dir, engine_limit)
    model = RemainingLifeLstm(n_features=prepared["n_features"])
    return fit_early_stopping(model, prepared, epochs, device, metrics_path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train the FD001 LSTM remaining-life model.")
    parser.add_argument(
        "--epochs",
        type=int,
        required=True,
        help="Maximum epochs. Early stopping may finish sooner.",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    result = train_and_score(epochs=args.epochs)
    print("FD001 LSTM")
    print("Dropped flat sensors: " + ", ".join(result["dropped_sensors"]))
    print(f"Training windows: {result['n_train_windows']}")
    print(f"RMSE: {result['rmse']:.2f} cycles")
    print(f"NASA score: {result['nasa_score']:.2f}")


if __name__ == "__main__":
    main()
