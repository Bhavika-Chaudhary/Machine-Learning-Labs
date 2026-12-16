import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LAB10_LOG_DIR", tempfile.mkdtemp(prefix="lab10_logs_"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from fastapi.testclient import TestClient

import config


@pytest.fixture(scope="session")
def client():
    from app import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def test_data():
    data = np.load(config.FIXTURES_DIR / "test_1000.npz")
    return data["x"], data["y"]


@pytest.fixture
def valid_image():
    return np.full((28, 28), 0.5, dtype=np.float32).tolist()
