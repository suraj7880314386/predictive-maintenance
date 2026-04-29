"""Pydantic models for FastAPI request/response validation."""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime


class SensorReading(BaseModel):
    temperature_c: float = Field(..., description="Temperature in Celsius")
    vibration_mm_s: float = Field(..., description="Vibration in mm/s")
    pressure_psi: float = Field(..., description="Pressure in PSI")
    rpm: float = Field(..., description="Rotations per minute")
    power_kw: float = Field(default=85.0)
    noise_db: float = Field(default=72.0)
    oil_viscosity: float = Field(default=45.0)
    current_amp: float = Field(default=12.0)
    operational_hours: int = Field(default=10000)

    model_config = {"json_schema_extra": {"examples": [{
        "temperature_c": 78.5,
        "vibration_mm_s": 4.2,
        "pressure_psi": 130.0,
        "rpm": 2800,
        "power_kw": 82.0,
        "noise_db": 78.0,
        "oil_viscosity": 38.0,
        "current_amp": 14.5,
        "operational_hours": 25000,
    }]}}


class PredictionResponse(BaseModel):
    failure_predicted: bool
    failure_probability: float
    risk_level: str
    rf_probability: float
    xgb_probability: float
    model_agreement: bool


class AnomalyResponse(BaseModel):
    is_anomaly: bool
    anomaly_score: float
    severity: str
    anomalous_sensors: List[Dict]


class EquipmentInfo(BaseModel):
    equipment_id: str
    equipment_type: str
    total_readings: int
    failure_count: int
    last_reading: str
    operational_hours: int


class KPIResponse(BaseModel):
    uptime_pct: float
    mtbf_hours: float
    failure_rate_per_1000h: float
    total_equipment: int
    active_alerts: int
    total_failures: int
    avg_temperature: float
    avg_vibration: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    data_available: bool
    equipment_count: int
