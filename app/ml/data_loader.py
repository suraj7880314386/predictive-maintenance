"""Data Loading Utilities — reads and prepares sensor data."""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta


def load_sensor_data(path: str = "data/sensor_data.csv") -> pd.DataFrame:
    """Load sensor CSV and parse timestamps."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)


def get_equipment_list(df: pd.DataFrame) -> List[Dict]:
    """Get list of all equipment with latest status."""
    equipment = []
    for eq_id in df["equipment_id"].unique():
        eq_df = df[df["equipment_id"] == eq_id]
        latest = eq_df.iloc[-1]

        equipment.append({
            "equipment_id": eq_id,
            "equipment_type": latest["equipment_type"],
            "total_readings": len(eq_df),
            "failure_count": int(eq_df["failure"].sum()),
            "last_reading": latest["timestamp"].isoformat(),
            "operational_hours": int(latest["operational_hours"]),
        })

    return equipment


def get_equipment_sensors(df: pd.DataFrame, equipment_id: str, hours: int = 168) -> pd.DataFrame:
    """Get recent sensor readings for an equipment unit."""
    eq_df = df[df["equipment_id"] == equipment_id].copy()
    cutoff = eq_df["timestamp"].max() - timedelta(hours=hours)
    return eq_df[eq_df["timestamp"] >= cutoff].reset_index(drop=True)


def calculate_kpis(df: pd.DataFrame) -> Dict:
    """Calculate key performance indicators from sensor data."""
    total_readings = len(df)
    failure_readings = df["failure"].sum()
    total_equipment = df["equipment_id"].nunique()

    # Uptime (% of readings without failure)
    uptime = (1 - failure_readings / max(total_readings, 1)) * 100

    # Mean Time Between Failures (in hours)
    failures_per_eq = df.groupby("equipment_id")["failure"].sum()
    total_hours_per_eq = df.groupby("equipment_id").size()
    mtbf_values = total_hours_per_eq / failures_per_eq.replace(0, 1)
    mtbf = float(mtbf_values.mean())

    # Failure rate (failures per 1000 hours)
    total_hours = total_readings  # 1 reading per hour
    failure_rate = (failure_readings / max(total_hours, 1)) * 1000

    # Equipment with recent failures (last 24h)
    latest = df.groupby("equipment_id").tail(24)
    active_alerts = int(latest["failure"].sum())

    # Average sensor values
    avg_temp = float(df["temperature_c"].mean())
    avg_vibration = float(df["vibration_mm_s"].mean())

    return {
        "uptime_pct": round(uptime, 2),
        "mtbf_hours": round(mtbf, 1),
        "failure_rate_per_1000h": round(failure_rate, 2),
        "total_equipment": total_equipment,
        "active_alerts": active_alerts,
        "total_failures": int(failure_readings),
        "avg_temperature": round(avg_temp, 1),
        "avg_vibration": round(avg_vibration, 2),
    }
