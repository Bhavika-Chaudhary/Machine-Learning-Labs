import os
from pathlib import Path

import numpy as np


class OnnxModel:
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("ORT_THREADS", "1"))
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.fixed_batch_one = model_input.shape[0] == 1

    def predict(self, x):
        if self.fixed_batch_one and len(x) > 1:
            return np.concatenate([self.predict(x[i:i + 1]) for i in range(len(x))])
        return self.session.run(None, {self.input_name: x})[0]


class TorchModel:
    def __init__(self, path):
        import torch

        self.torch = torch
        try:
            self.net = torch.jit.load(str(path), map_location="cpu")
        except RuntimeError:
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(obj, torch.nn.Module):
                self.net = obj
            else:
                from model_def import build_model

                self.net = build_model()
                state = obj.get("model_state_dict", obj.get("state_dict", obj))
                self.net.load_state_dict(state)
        self.net.eval()

    def predict(self, x):
        with self.torch.inference_mode():
            return self.net(self.torch.from_numpy(x)).numpy()


def load_model(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model artifact not found: {path}")
    if path.suffix == ".onnx":
        return OnnxModel(path)
    return TorchModel(path)
