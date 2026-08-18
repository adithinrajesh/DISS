import numpy as np
import pytest

from investment_sim.ml.calibration import ProbabilityCalibrator


def test_calibrator_returns_valid_probabilities() -> None:
    probabilities = np.array(
        [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    )
    y_true = np.array(
        [0, 0, 0, 1, 1, 1]
    )

    calibrator = ProbabilityCalibrator()

    calibrated = calibrator.fit_transform(
        probabilities,
        y_true,
    )

    assert len(calibrated) == len(probabilities)
    assert np.all(calibrated >= 0.0)
    assert np.all(calibrated <= 1.0)


def test_transform_before_fit_raises_error() -> None:
    calibrator = ProbabilityCalibrator()

    with pytest.raises(
        RuntimeError,
        match="must be fitted",
    ):
        calibrator.transform(
            np.array([0.5])
        )


def test_calibration_preserves_ordering() -> None:
    probabilities = np.array(
        [0.05, 0.20, 0.50, 0.80, 0.95]
    )
    y_true = np.array(
        [0, 0, 0, 1, 1]
    )

    calibrator = ProbabilityCalibrator()

    calibrated = calibrator.fit_transform(
        probabilities,
        y_true,
    )

    assert np.all(
        np.diff(calibrated) >= 0.0
    )