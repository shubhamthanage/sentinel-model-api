import logging
import time
from contextlib import asynccontextmanager

import xgboost
from fastapi import FastAPI, Request

from app import config
from app.model_service import ModelService
from app.schemas import BatchRequest, BatchResponse, Prediction, Transaction

log = logging.getLogger("sentinel")
logging.basicConfig(level=logging.INFO)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loaded once at startup, so every request only runs the (very fast) prediction.
    state["svc"] = ModelService(config.MODEL_PATH, config.METRICS_PATH, config.BLOCK_THRESHOLD)
    svc = state["svc"]
    log.info("model loaded: %d features, review threshold %.3f, block threshold %.2f",
             len(svc.features), svc.review_threshold, svc.block_threshold)
    yield
    state.clear()


app = FastAPI(title="SENTINEL fraud scoring API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


@app.get("/health")
def health():
    svc = state.get("svc")
    return {"status": "ok" if svc else "model_not_loaded", "model_version": svc.version if svc else None,
            "features": len(svc.features) if svc else 0, "review_threshold": svc.review_threshold if svc else None,
            "block_threshold": svc.block_threshold if svc else None, "xgboost": xgboost.__version__,
            "model_saved_with_xgboost": svc.saved_with if svc else None}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    return state["svc"].predict([tx])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest):
    preds = state["svc"].predict(body.transactions)
    return {"count": len(preds), "predictions": preds}
