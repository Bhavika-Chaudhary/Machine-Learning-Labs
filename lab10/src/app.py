import hashlib
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import config
from model_loader import load_model
from preprocess import InputError, prepare, to_array, to_probabilities

state = {}
log_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    state["model"] = load_model(config.MODEL_PATH)
    state["loaded_at"] = datetime.now(timezone.utc).isoformat()
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    yield
    state.clear()


app = FastAPI(title="Fashion-MNIST inference service", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: list[list[float]]


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: list[float]
    latency_ms: float


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    details = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=400, content={"error": "invalid request body", "details": details})


@app.exception_handler(InputError)
async def input_error_handler(request, exc):
    return JSONResponse(status_code=400, content={"error": str(exc)})


def log_request(record):
    line = json.dumps(record)
    with log_lock:
        with open(config.REQUEST_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


@app.get("/health")
def health():
    if "model" not in state:
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False})
    return {
        "status": "ok",
        "model_loaded": True,
        "model": config.MODEL_PATH.name,
        "loaded_at": state["loaded_at"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    start = time.perf_counter()
    arr = to_array(request.image)
    probs = to_probabilities(state["model"].predict(prepare(arr)))[0]
    pred = int(probs.argmax())
    latency_ms = (time.perf_counter() - start) * 1000
    log_request({
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": hashlib.sha256(arr.tobytes()).hexdigest()[:16],
        "prediction": pred,
        "confidence": round(float(probs[pred]), 6),
        "latency_ms": round(latency_ms, 3),
        "mean_pixel": round(float(arr.mean()), 6),
    })
    return PredictResponse(
        prediction=pred,
        label=config.CLASSES[pred],
        confidence=float(probs[pred]),
        probabilities=[float(p) for p in probs],
        latency_ms=latency_ms,
    )
