import numpy as np
import pytest

import config
from preprocess import InputError, prepare, to_array, to_probabilities, uint8_to_float


def test_valid_image_passes():
    arr = to_array(np.zeros((28, 28)).tolist())
    assert arr.shape == (28, 28)
    assert arr.dtype == np.float32


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (784,), (1, 28, 28), (28, 28, 3)])
def test_wrong_shape_rejected(shape):
    with pytest.raises(InputError, match="shape"):
        to_array(np.zeros(shape).tolist())


@pytest.mark.parametrize("value", [-0.1, 1.5, 255.0])
def test_out_of_range_rejected(value):
    img = np.zeros((28, 28))
    img[0, 0] = value
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        to_array(img.tolist())


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[3, 3] = np.nan
    with pytest.raises(InputError, match="NaN"):
        to_array(img.tolist())


def test_ragged_rejected():
    img = [[0.0] * 28 for _ in range(27)] + [[0.0] * 10]
    with pytest.raises(InputError):
        to_array(img)


def test_prepare_shape_and_normalization():
    x = prepare(np.full((28, 28), config.MEAN, dtype=np.float32))
    assert x.shape == (1, 1, 28, 28)
    assert x.dtype == np.float32
    if config.NORMALIZE:
        assert np.allclose(x, 0.0, atol=1e-6)


def test_prepare_batch():
    assert prepare(np.zeros((5, 28, 28))).shape == (5, 1, 28, 28)


def test_uint8_to_float_range():
    x = uint8_to_float(np.array([[0, 255]], dtype=np.uint8))
    assert x.min() == 0.0 and x.max() == 1.0


def test_softmax_rows_sum_to_one():
    probs = to_probabilities(np.array([[2.0, -1.0, 0.5], [10.0, 10.0, 10.0]]))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0].argmax() == 0


def test_probabilities_passed_through():
    p = np.array([[0.7, 0.2, 0.1]])
    assert np.allclose(to_probabilities(p), p)
