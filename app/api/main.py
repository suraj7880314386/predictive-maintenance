"""FastAPI Application — Predictive Maintenance API."""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
)

app = FastAPI(
    title="Predictive Maintenance API",
    description="REST API for equipment failure prediction and anomaly detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/")
async def root():
    return {
        "name": "Predictive Maintenance API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/api/predict", "/api/kpis", "/api/equipment", "/api/anomalies/check"],
    }
