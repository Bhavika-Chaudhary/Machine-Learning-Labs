import numpy as np

from monitoring import drift_test, psi, should_retrain


def test_no_drift_on_same_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.29, 0.08, 5000)
    recent = rng.normal(0.29, 0.08, 300)
    result = drift_test(ref, recent)
    assert result["alert"] is False
    assert result["psi"] < 0.2


def test_drift_on_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.29, 0.08, 5000)
    recent = rng.normal(0.29, 0.08, 300) + 0.2
    result = drift_test(ref, recent)
    assert result["alert"] is True
    assert result["ks_p"] < 0.01
    assert result["psi"] > 0.2


def test_psi_zero_for_identical():
    x = np.linspace(0, 1, 1000)
    assert psi(x, x) < 1e-6


def test_retrain_after_three_drift_days():
    assert should_retrain([False, True, True, True])[0] is True
    assert should_retrain([True, True, False])[0] is False
    assert should_retrain([True, False, True, True])[0] is False


def test_retrain_on_accuracy_drop():
    assert should_retrain([], current_accuracy=0.80, baseline_accuracy=0.90)[0] is True
    assert should_retrain([], current_accuracy=0.87, baseline_accuracy=0.90)[0] is False
