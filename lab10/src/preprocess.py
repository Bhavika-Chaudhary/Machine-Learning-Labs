import numpy as np

import config


class InputError(ValueError):
    pass


def to_array(image):
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a 28x28 nested list of numbers")
    if arr.shape != (config.IMG_SIZE, config.IMG_SIZE):
        raise InputError(f"image must have shape [28, 28], got {list(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise InputError(
            f"pixel values must be in [0, 1], got min={arr.min():.3f} max={arr.max():.3f}"
        )
    return arr


def prepare(images):
    x = np.asarray(images, dtype=np.float32).reshape(-1, 1, config.IMG_SIZE, config.IMG_SIZE)
    if config.NORMALIZE:
        x = (x - config.MEAN) / config.STD
    return x.astype(np.float32)


def uint8_to_float(images):
    return np.asarray(images, dtype=np.float32) / 255.0


def to_probabilities(outputs):
    out = np.asarray(outputs, dtype=np.float64)
    looks_like_probs = (out >= 0).all() and np.allclose(out.sum(axis=1), 1.0, atol=1e-3)
    if looks_like_probs:
        return out
    shifted = out - out.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
