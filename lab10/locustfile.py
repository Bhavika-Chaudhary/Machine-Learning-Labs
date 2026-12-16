from pathlib import Path

import numpy as np
from locust import HttpUser, between, task

data = np.load(Path(__file__).resolve().parent / "tests" / "fixtures" / "test_1000.npz")
PAYLOADS = [{"image": (img.astype(np.float32) / 255.0).tolist()} for img in data["x"]]


class InferenceUser(HttpUser):
    wait_time = between(0, 0)

    @task
    def predict(self):
        payload = PAYLOADS[np.random.randint(len(PAYLOADS))]
        self.client.post("/predict", json=payload)
