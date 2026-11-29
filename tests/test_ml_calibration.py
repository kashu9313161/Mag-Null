"""P8 calibration: ECE, Brier, temperature scaling, isotonic."""

import numpy as np
import pytest

from magnull.ml.calibration import (IsotonicCalibrator, _pav, apply_temperature, brier, ece,
                                    fit_temperature, softmax)


def overconfident(n=4000, k=4, seed=0, scale=4.0):
    """Logits whose true calibration needs T = scale: the model is too sharp."""
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(0, 1.2, (n, k))
    y = np.array([rng.choice(k, p=p) for p in softmax(true_logits)])
    return true_logits * scale, y


def test_ece_and_brier_on_known_cases():
    y = np.array([0, 1, 1, 0])
    perfect = np.eye(2)[y]
    assert ece(perfect, y) == 0.0 and brier(perfect, y) == 0.0
    half = np.full((4, 2), 0.5)
    assert brier(half, y) == pytest.approx(0.5)                # (0.5^2 + 0.5^2) per sample
    wrong = np.eye(2)[1 - y]
    assert ece(wrong, y) == pytest.approx(1.0) and brier(wrong, y) == pytest.approx(2.0)


def test_temperature_scaling_recovers_t_and_lowers_ece_and_brier():
    logits, y = overconfident()
    fit_l, fit_y, test_l, test_y = logits[:2000], y[:2000], logits[2000:], y[2000:]
    t = fit_temperature(fit_l, fit_y)
    assert t == pytest.approx(4.0, rel=0.25)
    before, after = softmax(test_l), apply_temperature(test_l, t)
    assert ece(after, test_y) < 0.5 * ece(before, test_y)
    assert brier(after, test_y) < brier(before, test_y)
    assert np.array_equal(before.argmax(1), after.argmax(1))    # ranking (accuracy) unchanged


def test_isotonic_maps_are_monotone_and_rows_sum_to_one():
    logits, y = overconfident(seed=1)
    p = softmax(logits)
    cal = IsotonicCalibrator().fit(p[:2000], y[:2000])
    for kx, ky in cal.maps:
        assert np.all(np.diff(ky) >= -1e-12) and np.all(np.diff(kx) >= 0)
    q = cal.transform(p[2000:])
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    assert ece(q, y[2000:]) < ece(p[2000:], y[2000:])


def test_pav_pools_violations():
    kx, ky = _pav(np.array([1.0, 2, 3, 4]), np.array([0.0, 1, 0, 1]))
    assert np.all(np.diff(ky) >= 0)
    assert np.interp(2.5, kx, ky) == pytest.approx(0.5)        # the 1,0 pair pooled to 0.5


def test_sigmoid_and_temperature_on_probabilities_improve_overconfident_scores():
    from magnull.ml.calibration import CALIBRATORS
    logits, y = overconfident(seed=2)
    p = softmax(logits)
    for name in ("temperature", "sigmoid"):
        cal = CALIBRATORS[name]().fit(p[:2000], y[:2000])
        q = cal.transform(p[2000:])
        np.testing.assert_allclose(q.sum(axis=1), 1.0)
        assert brier(q, y[2000:]) < brier(p[2000:], y[2000:]), name
    assert CALIBRATORS["none"]().fit(p, y).transform(p) is p
