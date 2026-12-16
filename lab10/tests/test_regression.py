import numpy as np

import config
from model_loader import load_model
from preprocess import prepare, to_probabilities, uint8_to_float


def test_fixture_is_fixed(test_data):
    x, y = test_data
    assert x.shape == (1000, 28, 28)
    assert y.shape == (1000,)


def test_accuracy_above_threshold(test_data):
    x, y = test_data
    model = load_model(config.MODEL_PATH)
    probs = to_probabilities(model.predict(prepare(uint8_to_float(x))))
    accuracy = float((probs.argmax(axis=1) == y).mean())
    print(f"\naccuracy={accuracy:.4f} threshold={config.ACCURACY_THRESHOLD:.4f} (Lab 8 {config.LAB8_ACCURACY:.4f} - 0.02)")
    assert accuracy >= config.ACCURACY_THRESHOLD


def test_predictions_are_deterministic(test_data):
    x, _ = test_data
    model = load_model(config.MODEL_PATH)
    batch = prepare(uint8_to_float(x[:50]))
    assert np.array_equal(model.predict(batch).argmax(1), model.predict(batch).argmax(1))
