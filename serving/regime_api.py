"""FastAPI phục vụ model regime (hướng served AI).

Spark (hoặc script dự báo hằng ngày) gửi một hoặc nhiều dòng feature, API trả xác suất 4 lớp kèm model_id để
ghi vào database. Model nạp một lần khi khởi động từ REGIME_MODEL_DIR (mặc định data/models/regime).

Endpoint:
- GET  /health                 : trạng thái, số model đã nạp
- GET  /models                 : metadata các model
- POST /predict                : {"horizon": 20, "rows": [{"date": "2026-12-04", "features": {...}}]}
  Chọn model theo horizon và track (model mới nhất của horizon đó trong track, mặc định "price"; hoặc chỉ định
  model_id). Track "full": model dùng thêm feature tin (sự kiện, sentiment, entity), chạy song song với model chính. Feature phải đủ và không thừa
  tên lạ, để pipeline lệch phiên bản feature thì báo lỗi ngay thay vì dự báo sai. Giá trị null được coi là thiếu (NaN).
Mọi response có header X-Process-Time-Ms (thời gian xử lý phía server) để đo độ trễ khi so sánh với embedded.

Chạy: .venv/bin/uvicorn serving.regime_api:app --host 0.0.0.0 --port 8000
"""
import time
from contextlib import asynccontextmanager
from datetime import date as Date
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from features.regime_labels import CLASSES
from models.regime.artifact import MODEL_DIR, RegimeModel, load_models

MAX_ROWS = 5000


class FeatureRow(BaseModel):
    date: Date
    features: dict[str, float | None]


class PredictRequest(BaseModel):
    horizon: int = 20
    track: str = "price"
    model_id: str | None = None
    rows: Annotated[list[FeatureRow], Field(min_length=1, max_length=MAX_ROWS)]


class Prediction(BaseModel):
    date: Date
    label: str
    proba: dict[str, float]


class PredictResponse(BaseModel):
    model_id: str
    horizon: int
    label_version: str
    predictions: list[Prediction]


def pick_model(models: dict[str, RegimeModel], horizon: int, model_id: str | None, track: str = "price") -> RegimeModel:
    if model_id is not None:
        m = models.get(model_id)
        if m is None:
            raise HTTPException(404, f"không có model {model_id}")
        if m.horizon != horizon:
            raise HTTPException(422, f"model {model_id} dự báo H={m.horizon}, không phải H={horizon}")
        return m
    cands = [m for m in models.values() if m.horizon == horizon and m.track == track]
    if not cands:
        raise HTTPException(404, f"không có model cho H={horizon}, track={track}")
    return max(cands, key=lambda m: m.meta["trained_at"])


def create_app(model_dir: Path = MODEL_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.models = load_models(model_dir)
        if not app.state.models:
            raise RuntimeError(f"không có model nào trong {model_dir}; chạy models.regime.train trước")
        yield

    app = FastAPI(title="Regime forecaster", version="1", lifespan=lifespan)

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        resp.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.3f}"
        return resp

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "n_models": len(request.app.state.models)}

    @app.get("/models")
    def models(request: Request) -> list[dict]:
        return [m.meta for m in request.app.state.models.values()]

    @app.post("/predict")
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        m = pick_model(request.app.state.models, req.horizon, req.model_id, req.track)
        expected = set(m.features)
        for r in req.rows:
            got = set(r.features)
            if got != expected:
                raise HTTPException(422, {"date": str(r.date), "missing": sorted(expected - got), "unknown": sorted(got - expected)})
        x = pd.DataFrame([r.features for r in req.rows], columns=m.features).astype(float)
        proba = m.predict_proba(x)
        preds = [Prediction(date=r.date, label=CLASSES[int(np.argmax(p))], proba=dict(zip(CLASSES, map(float, p))))
                 for r, p in zip(req.rows, proba)]
        return PredictResponse(model_id=m.model_id, horizon=m.horizon, label_version=m.meta["label_version"], predictions=preds)

    return app


app = create_app()
