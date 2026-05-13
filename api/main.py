"""
FastAPI backend cho dự đoán tiền điện realtime.

Chạy local:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "model" / "rf_model.joblib"

model = joblib.load(MODEL_PATH)


class PredictRequest(BaseModel):
    loai_nha_enc: int = Field(0, ge=0, le=2)
    dien_tich: float = Field(..., ge=5, le=250)
    tang: float = Field(..., ge=0, le=60)
    so_nguoi: int = Field(..., ge=1, le=15)
    so_may_lanh: int = Field(..., ge=0, le=10)
    so_quat: int = Field(..., ge=0, le=20)
    tu_lanh_enc: int = Field(..., ge=0, le=1)
    binh_nl_enc: int = Field(..., ge=0, le=1)
    gio_may_lanh_num: float = Field(..., ge=0, le=24)
    gia_kwh: float = Field(4500.0, ge=500, le=20000)


class PredictResponse(BaseModel):
    predicted_vnd: float
    lower_vnd: float
    upper_vnd: float
    avg_price_vnd_per_kwh: float
    estimated_kwh: float
    rf_predicted_vnd: float
    breakdown_vnd: dict[str, float]


app = FastAPI(title="Electricity Predictor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5000",
        "http://127.0.0.1:5000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5501",
        "http://127.0.0.1:5501",
        "file://",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    # Phòng trọ: tang chỉ nhận 0 hoặc 1 (gác lửng)
    tang_effective = (
        payload.tang if payload.loai_nha_enc != 0
        else max(0, min(1, round(payload.tang)))
    )

    # loai_nha_enc là feature đầu tiên — phải khớp thứ tự trong FEATURES của clean.py
    feature_values = np.array(
        [
            payload.loai_nha_enc,
            payload.dien_tich,
            tang_effective,
            payload.so_nguoi,
            payload.so_may_lanh,
            payload.so_quat,
            payload.tu_lanh_enc,
            payload.binh_nl_enc,
            payload.gio_may_lanh_num,
        ],
        dtype=float,
    ).reshape(1, -1)

    total = max(0.0, float(model.predict(feature_values)[0]))

    # Ước tính kWh từ heuristic thiết bị
    nha_label_factor = [1.0, 1.08, 1.15][payload.loai_nha_enc]
    kwh_ac = payload.so_may_lanh * payload.gio_may_lanh_num * 0.9 * 30
    kwh_fan = payload.so_quat * 0.075 * 10 * 30
    kwh_fridge = 0.04 * 24 * 30 if payload.tu_lanh_enc else 0.0
    kwh_heater = payload.so_nguoi * 2.0 * 0.3 * 30 if payload.binh_nl_enc else 0.0
    kwh_base = (payload.so_nguoi * 0.3 * 30 + payload.dien_tich * 0.03 * 30) * nha_label_factor
    kwh_total = max(10.0, kwh_ac + kwh_fan + kwh_fridge + kwh_heater + kwh_base)

    # Tiền tính từ kWh × giá người dùng nhập — nhất quán với ô nhập liệu
    price_total = kwh_total * payload.gia_kwh

    # Breakdown theo tỉ lệ kWh từng thiết bị × giá người dùng nhập
    energy_map = {
        "dien_tich_va_tang": max(0.0, payload.dien_tich * 0.03 * 30 + tang_effective * 2.0),
        "so_nguoi": max(0.0, payload.so_nguoi * 0.3 * 30),
        "may_lanh_va_gio": max(0.0, kwh_ac),
        "quat": max(0.0, kwh_fan),
        "tu_lanh_va_binh_nl": max(0.0, kwh_fridge + kwh_heater),
    }
    energy_sum = sum(energy_map.values()) or 1.0
    breakdown_vnd = {
        key: price_total * (value / energy_sum) for key, value in energy_map.items()
    }
    breakdown_vnd["loai_nha"] = price_total * (nha_label_factor - 1.0) / nha_label_factor

    margin = kwh_total * payload.gia_kwh * 0.15  # ±15% dải dao động
    return PredictResponse(
        predicted_vnd=price_total,
        lower_vnd=max(0.0, price_total - margin),
        upper_vnd=price_total + margin,
        avg_price_vnd_per_kwh=payload.gia_kwh,
        estimated_kwh=kwh_total,
        rf_predicted_vnd=total,
        breakdown_vnd=breakdown_vnd,
    )

