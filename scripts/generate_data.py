"""
Synthetic Sensor Data Generator
Generates realistic equipment sensor data with failure events for training.

Usage: python scripts/generate_data.py
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

# ─── Configuration ────────────────────────────────────────

NUM_EQUIPMENT = 20
DAYS = 180
READINGS_PER_DAY = 24  # Hourly readings
FAILURE_RATE = 0.08  # 8% of readings near failure

EQUIPMENT_TYPES = ["Pump", "Compressor", "Turbine", "Motor", "Generator"]

# Normal operating ranges per sensor
SENSOR_RANGES = {
    "temperature_c": {"mean": 65, "std": 8, "failure_shift": 25},
    "vibration_mm_s": {"mean": 2.5, "std": 0.8, "failure_shift": 4.0},
    "pressure_psi": {"mean": 150, "std": 15, "failure_shift": -40},
    "rpm": {"mean": 3000, "std": 200, "failure_shift": -600},
    "power_kw": {"mean": 85, "std": 10, "failure_shift": -30},
    "noise_db": {"mean": 72, "std": 5, "failure_shift": 15},
    "oil_viscosity": {"mean": 45, "std": 5, "failure_shift": -15},
    "current_amp": {"mean": 12, "std": 2, "failure_shift": 5},
}


def generate_sensor_data():
    """Generate synthetic sensor data with realistic failure patterns."""
    print("Generating synthetic sensor data...")

    records = []
    total_readings = NUM_EQUIPMENT * DAYS * READINGS_PER_DAY

    for eq_id in range(1, NUM_EQUIPMENT + 1):
        eq_type = EQUIPMENT_TYPES[(eq_id - 1) % len(EQUIPMENT_TYPES)]
        eq_name = f"{eq_type}-{eq_id:03d}"

        # Equipment-specific baseline variation
        eq_offset = np.random.normal(0, 0.1)

        # Generate failure windows (periods leading up to failure)
        num_failures = np.random.randint(2, 6)
        failure_starts = sorted(np.random.randint(10, DAYS - 5, size=num_failures))

        start_time = datetime(2025, 7, 1)

        for day in range(DAYS):
            for hour in range(READINGS_PER_DAY):
                timestamp = start_time + timedelta(days=day, hours=hour)

                # Check if we're in a failure approach window
                days_to_failure = None
                in_failure_window = False
                for fs in failure_starts:
                    if fs - 7 <= day <= fs:
                        in_failure_window = True
                        days_to_failure = fs - day
                        break

                # Determine failure label
                # failure = 1 means failure will happen within 24 hours
                failure = 1 if (in_failure_window and days_to_failure is not None and days_to_failure <= 1) else 0

                # Generate sensor readings
                readings = {}
                for sensor, config in SENSOR_RANGES.items():
                    base = config["mean"] * (1 + eq_offset)
                    noise = np.random.normal(0, config["std"])

                    # Gradual degradation approaching failure
                    if in_failure_window and days_to_failure is not None:
                        degradation = config["failure_shift"] * (1 - days_to_failure / 7)
                        noise += degradation
                        # Add spikes
                        if np.random.random() < 0.15:
                            noise += config["failure_shift"] * 0.5 * np.random.random()

                    readings[sensor] = round(base + noise, 2)

                # Add operational hours (increases over time)
                operational_hours = day * 24 + hour + np.random.randint(1000, 50000)

                # Calculate derived features
                readings["temp_vibration_ratio"] = round(
                    readings["temperature_c"] / max(readings["vibration_mm_s"], 0.1), 2
                )
                readings["power_efficiency"] = round(
                    readings["power_kw"] / max(readings["current_amp"], 0.1), 2
                )

                record = {
                    "timestamp": timestamp,
                    "equipment_id": eq_name,
                    "equipment_type": eq_type,
                    "operational_hours": operational_hours,
                    **readings,
                    "failure": failure,
                }
                records.append(record)

    df = pd.DataFrame(records)

    # Ensure reasonable failure rate
    failure_pct = df["failure"].mean() * 100
    print(f"Total records: {len(df):,}")
    print(f"Failure rate: {failure_pct:.2f}%")
    print(f"Equipment: {NUM_EQUIPMENT}")
    print(f"Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")

    # Save
    os.makedirs("data", exist_ok=True)
    output_path = "data/sensor_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\n✅ Saved to {output_path}")

    # Print sample
    print("\nSample data:")
    print(df.head(3).to_string())
    print(f"\nColumn dtypes:\n{df.dtypes}")

    return df


if __name__ == "__main__":
    generate_sensor_data()
