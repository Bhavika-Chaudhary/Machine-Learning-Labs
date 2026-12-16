import json

import numpy as np

import config


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid(client, valid_image):
    r = client.post("/predict", json={"image": valid_image})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["prediction"] < 10
    assert body["label"] == config.CLASSES[body["prediction"]]
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
    assert body["confidence"] == max(body["probabilities"])


def test_predict_real_image(client, test_data):
    x, y = test_data
    r = client.post("/predict", json={"image": (x[0] / 255.0).tolist()})
    assert r.status_code == 200


def test_wrong_shape_returns_400(client):
    r = client.post("/predict", json={"image": np.zeros((28, 27)).tolist()})
    assert r.status_code == 400
    assert "shape" in r.json()["error"]


def test_out_of_range_returns_400(client):
    r = client.post("/predict", json={"image": np.full((28, 28), 255.0).tolist()})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["error"]


def test_missing_field_returns_400(client):
    r = client.post("/predict", json={"pixels": []})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid request body"


def test_non_numeric_returns_400(client):
    img = [["a"] * 28 for _ in range(28)]
    r = client.post("/predict", json={"image": img})
    assert r.status_code == 400


def test_invalid_json_returns_400(client):
    r = client.post("/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_request_is_logged(client, valid_image):
    client.post("/predict", json={"image": valid_image})
    last = json.loads(config.REQUEST_LOG.read_text(encoding="utf-8").strip().splitlines()[-1])
    for key in ["time", "input_hash", "prediction", "confidence", "latency_ms"]:
        assert key in last
    assert len(last["input_hash"]) == 16
