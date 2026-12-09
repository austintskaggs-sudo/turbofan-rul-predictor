import numpy as np

from turbofan.metrics import nasa_score, rmse


def test_rmse_of_a_perfect_prediction_is_zero():
    assert rmse([10.0, 20.0], [10.0, 20.0]) == 0


def test_rmse_matches_root_mean_square():
    assert rmse([0.0, 0.0], [3.0, 4.0]) == np.sqrt(12.5)


def test_nasa_score_is_zero_when_prediction_matches():
    assert nasa_score([100.0], [100.0]) == 0


def test_nasa_score_penalizes_late_predictions_more_than_early_ones():
    late = nasa_score([100.0], [110.0])
    early = nasa_score([100.0], [90.0])

    assert late == np.exp(1.0) - 1.0
    assert early == np.exp(10.0 / 13.0) - 1.0
    assert late > early
