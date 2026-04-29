"""FastAPI route definitions."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.api.schemas import (
    SensorReading, PredictionResponse, AnomalyResponse,
    EquipmentInfo, KPIResponse, HealthResponse,
)
from app.ml.predictor import predictor
from app.ml.anomaly import anomaly_detector
from app.ml.data_loader import load_sensor_data, get_equipment_list, get_equipment_sensors, calculate_kpis

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Predictive Maintenance"])

# Cache loaded data
_df = None

def _get_data():
    global _df
    if _df is None:
        try:
            _df = load_sensor_data()
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="Sensor data not found. Run generate_data.py first.")
    return _df


@router.post("/predict", response_model=PredictionResponse)
async def predict_failure(reading: SensorReading):
    """Predict equipment failure from sensor readings."""
    try:
        sensor_dict = reading.model_dump()
        # Add derived features
        sensor_dict["temp_vibration_ratio"] = sensor_dict["temperature_c"] / max(sensor_dict["vibration_mm_s"], 0.1)
        sensor_dict["power_efficiency"] = sensor_dict["power_kw"] / max(sensor_dict["current_amp"], 0.1)

        result = predictor.predict(sensor_dict)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/batch")
async def predict_batch(readings: list[SensorReading]):
    """Batch prediction for multiple equipment."""
    results = []
    for reading in readings:
        sensor_dict = reading.model_dump()
        sensor_dict["temp_vibration_ratio"] = sensor_dict["temperature_c"] / max(sensor_dict["vibration_mm_s"], 0.1)
        sensor_dict["power_efficiency"] = sensor_dict["power_kw"] / max(sensor_dict["current_amp"], 0.1)
        result = predictor.predict(sensor_dict)
        results.append(result)
    return results


@router.post("/anomalies/check", response_model=AnomalyResponse)
async def check_anomaly(reading: SensorReading):
    """Check if a sensor reading is anomalous."""
    try:
        sensor_dict = reading.model_dump()
        sensor_dict["temp_vibration_ratio"] = sensor_dict["temperature_c"] / max(sensor_dict["vibration_mm_s"], 0.1)
        sensor_dict["power_efficiency"] = sensor_dict["power_kw"] / max(sensor_dict["current_amp"], 0.1)

        result = anomaly_detector.detect(sensor_dict)
        return AnomalyResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/equipment")
async def list_equipment():
    """List all equipment with status."""
    df = _get_data()
    equipment = get_equipment_list(df)
    return {"equipment": equipment, "total": len(equipment)}


@router.get("/sensors/{equipment_id}")
async def get_sensors(equipment_id: str, hours: int = Query(default=168, ge=1, le=4320)):
    """Get sensor history for an equipment unit."""
    df = _get_data()
    eq_df = get_equipment_sensors(df, equipment_id, hours)

    if eq_df.empty:
        raise HTTPException(status_code=404, detail=f"Equipment {equipment_id} not found")

    return {
        "equipment_id": equipment_id,
        "readings": eq_df.to_dict(orient="records"),
        "count": len(eq_df),
    }


@router.get("/kpis", response_model=KPIResponse)
async def get_kpis():
    """Get current KPI values."""
    df = _get_data()
    kpis = calculate_kpis(df)
    return KPIResponse(**kpis)


@router.get("/features/importance")
async def feature_importance(top_n: int = Query(default=15, ge=5, le=30)):
    """Get feature importance from the XGBoost model."""
    try:
        importance = predictor.get_feature_importance(top_n)
        return {"features": importance}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """API health check."""
    import os
    models_exist = all(
        os.path.exists(f"models/{m}")
        for m in ["random_forest.joblib", "xgboost.joblib", "isolation_forest.joblib"]
    )
    data_exists = os.path.exists("data/sensor_data.csv")

    return HealthResponse(
        status="healthy",
        models_loaded=models_exist,
        data_available=data_exists,
        equipment_count=20 if data_exists else 0,
    )
