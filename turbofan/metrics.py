"""FD001 test metrics: RMSE and the asymmetric NASA score."""

import numpy as np


def rmse(y_true, y_pred) -> float:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((predicted - truth) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM 2008 score. Late predictions (RUL too high) cost more than early ones."""
    error = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    penalty = np.where(
        error < 0,
        np.exp(-error / 13.0) - 1.0,
        np.exp(error / 10.0) - 1.0,
    )
    return float(np.sum(penalty))
