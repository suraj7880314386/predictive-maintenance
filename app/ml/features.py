"""Feature Engineering — transforms raw sensor data into ML-ready features."""

import pandas as pd
import numpy as np
from typing import Tuple, List

# Core sensor columns used as features
SENSOR_COLUMNS = [
    "temperature_c", "vibration_mm_s", "pressure_psi", "rpm",
    "power_kw", "noise_db", "oil_viscosity", "current_amp",
    "operational_hours", "temp_vibration_ratio", "power_efficiency",
]

TARGET_COLUMN = "failure"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling window and statistical features to sensor data.

    New features per sensor:
    - Rolling mean (6h, 24h window)
    - Rolling std (6h, 24h window)
    - Rate of change (difference)
    - Z-score (deviation from mean)
    """
    df = df.copy()
    df = df.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)

    key_sensors = ["temperature_c", "vibration_mm_s", "pressure_psi", "rpm"]

    for sensor in key_sensors:
        # Group by equipment for rolling calculations
        grouped = df.groupby("equipment_id")[sensor]

        # Rolling statistics
        df[f"{sensor}_rolling_mean_6h"] = grouped.transform(
            lambda x: x.rolling(6, min_periods=1).mean()
        )
        df[f"{sensor}_rolling_std_6h"] = grouped.transform(
            lambda x: x.rolling(6, min_periods=1).std().fillna(0)
        )
        df[f"{sensor}_rolling_mean_24h"] = grouped.transform(
            lambda x: x.rolling(24, min_periods=1).mean()
        )
        df[f"{sensor}_rolling_std_24h"] = grouped.transform(
            lambda x: x.rolling(24, min_periods=1).std().fillna(0)
        )

        # Rate of change
        df[f"{sensor}_diff"] = grouped.transform(lambda x: x.diff().fillna(0))

        # Z-score
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, 1)
        df[f"{sensor}_zscore"] = (df[sensor] - mean) / std

    # Fill any remaining NaN
    df = df.fillna(0)

    return df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Get all numeric feature columns (excluding target and metadata)."""
    exclude = ["timestamp", "equipment_id", "equipment_type", TARGET_COLUMN]
    feature_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col not in exclude
    ]
    return feature_cols


def prepare_train_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Full pipeline: engineer features → split X, y.

    Returns:
        (X, y, feature_names)
    """
    df = engineer_features(df)
    feature_cols = get_feature_columns(df)

    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    return X, y, feature_cols
