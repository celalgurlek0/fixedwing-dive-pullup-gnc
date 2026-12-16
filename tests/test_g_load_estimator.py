import math

import pytest

from px4_dive_recovery.g_load_estimator import GRAVITY, GLoadEstimator


def test_level_flight_stays_at_one_g() -> None:
    estimator = GLoadEstimator(filter_alpha=0.15)
    g = 1.0
    for _ in range(10):
        g = estimator.filter(0.0, 0.0, -GRAVITY)
    assert g == pytest.approx(1.0, abs=1e-9)


def test_step_response_follows_lpf_equation() -> None:
    alpha = 0.2
    estimator = GLoadEstimator(filter_alpha=alpha)

    g1 = estimator.filter(0.0, 0.0, -3.0 * GRAVITY)
    expected_g1 = alpha * 3.0 + (1.0 - alpha) * 1.0
    assert g1 == pytest.approx(expected_g1, abs=1e-9)

    g2 = estimator.filter(0.0, 0.0, -3.0 * GRAVITY)
    expected_g2 = alpha * 3.0 + (1.0 - alpha) * expected_g1
    assert g2 == pytest.approx(expected_g2, abs=1e-9)


def test_converges_to_constant_load() -> None:
    estimator = GLoadEstimator(filter_alpha=0.2)
    g = 1.0
    for _ in range(60):
        g = estimator.filter(0.0, 0.0, -2.5 * GRAVITY)
    assert g == pytest.approx(2.5, abs=1e-4)


def test_uses_3d_acceleration_magnitude() -> None:
    estimator = GLoadEstimator(filter_alpha=1.0)
    component = (2.0 * GRAVITY) / math.sqrt(3.0)
    g = estimator.filter(component, -component, component)
    assert g == pytest.approx(2.0, abs=1e-9)
