"""Transformer encoder for FD001 remaining useful life."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from turbofan.lstm import (
    SEED,
    WINDOW_SIZE,
    fit_early_stopping,
    prepare_fd001,
    resolve_device,
    set_seed,
)

# Width of each position after the sensor projection. 64 divides evenly into 4 heads.
D_MODEL = 64
# Attention heads. Each one looks at the 30 cycles with its own 16-number slice of d_model.
N_HEADS = 4
# Encoder blocks stacked on top of each other.
NUM_LAYERS = 2
# Width of the small network inside each encoder block, after attention.
FEEDFORWARD_SIZE = 128
# Fraction of values dropped inside each encoder block during training.
DROPOUT = 0.1
DEFAULT_METRICS_PATH = Path("results") / "transformer_metrics.json"


class RemainingLifeTransformer(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        # Maps one cycle's sensor values into the 64-number width the encoder expects.
        self.input_projection = nn.Linear(n_features, D_MODEL)
        # A learned vector for each of the 30 positions, so the model can tell cycles apart.
        self.position = nn.Embedding(WINDOW_SIZE, D_MODEL)
        block = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FEEDFORWARD_SIZE,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=NUM_LAYERS)
        # Turns the window summary into one remaining-life number.
        self.head = nn.Linear(D_MODEL, 1)

    def forward(self, cycles: torch.Tensor) -> torch.Tensor:
        length = cycles.shape[1]
        positions = torch.arange(length, device=cycles.device)
        hidden = self.input_projection(cycles) + self.position(positions)
        encoded = self.encoder(hidden)
        # Average the 30 position vectors into one summary of the window.
        pooled = encoded.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def train_on_arrays(
    windows,
    targets,
    train_mask,
    val_mask,
    test_windows,
    truth,
    epochs: int,
    device=None,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
) -> dict:
    """Train on arrays that are already windows. Used by the fast test."""
    set_seed(SEED)
    device = resolve_device(device)
    model = RemainingLifeTransformer(n_features=windows.shape[-1])
    prepared = {
        "windows": windows,
        "targets": np.asarray(targets, dtype=float),
        "train_mask": np.asarray(train_mask),
        "val_mask": np.asarray(val_mask),
        "test_windows": test_windows,
        "truth": np.asarray(truth, dtype=float),
        "dropped_sensors": [],
        "train_ids": [],
        "val_ids": [],
    }
    return fit_early_stopping(model, prepared, epochs, device, metrics_path)


def train_and_score(
    epochs: int,
    data_dir: Path | str = "data",
    device=None,
    engine_limit: int | None = None,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
    save_model: Path | str | None = None,
) -> dict:
    set_seed(SEED)
    device = resolve_device(device)
    prepared = prepare_fd001(data_dir, engine_limit)
    model = RemainingLifeTransformer(n_features=prepared["n_features"])
    result = fit_early_stopping(model, prepared, epochs, device, metrics_path)
    if save_model is not None:
        save_checkpoint(
            model,
            save_model,
            prepared["n_features"],
            result["validation_rmse"],
            prepared["feature_names"],
        )
    return result


def save_checkpoint(model, path, n_features: int, validation_rmse: float, feature_names) -> None:
    """Save the restored best weights, not the weights from the final epoch."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(
        {
            "state_dict": cpu_state,
            "n_features": n_features,
            "validation_rmse": float(validation_rmse),
            "feature_names": list(feature_names),
        },
        path,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train the FD001 Transformer remaining-life model.")
    parser.add_argument(
        "--epochs",
        type=int,
        required=True,
        help="Maximum epochs. Early stopping may finish sooner.",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Path for the best checkpoint. The advisor loads this file.",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    result = train_and_score(epochs=args.epochs, save_model=args.save_model)
    print("FD001 Transformer")
    print("Dropped flat sensors: " + ", ".join(result["dropped_sensors"]))
    print(f"Training windows: {result['n_train_windows']}")
    print(f"RMSE: {result['rmse']:.2f} cycles")
    print(f"NASA score: {result['nasa_score']:.2f}")


if __name__ == "__main__":
    main()
