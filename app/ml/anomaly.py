"""Anomaly Detection — Isolation Forest based anomaly detector."""

import os
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """Detects anomalous sensor readings using Isolation Forest."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self._model = None
        self._scaler = None
        self._feature_names = None

    def _load(self):
        if self._model is not None:
            return
        try:
            self._model = joblib.load(os.path.join(self.models_dir, "isolation_forest.joblib"))
            self._scaler = joblib.load(os.path.join(self.models_dir, "scaler.joblib"))
            self._feature_names = joblib.load(os.path.join(self.models_dir, "feature_names.joblib"))
            logger.info("Anomaly detector loaded")
        except FileNotFoundError as e:
            logger.error(f"Anomaly model not found: {e}")
            raise

    def detect(self, sensor_data: Dict[str, float]) -> Dict:
        """
        Check if a sensor reading is anomalous.

        Returns:
            Dict with is_anomaly, anomaly_score, and details
        """
        self._load()

        features = pd.DataFrame([sensor_data])
        for col in self._feature_names:
            if col not in features.columns:
                features[col] = 0
        features = features[self._feature_names]

        scaled = self._scaler.transform(features)

        # Isolation Forest: -1 = anomaly, 1 = normal
        prediction = self._model.predict(scaled)[0]
        score = self._model.decision_function(scaled)[0]

        is_anomaly = prediction == -1

        # Identify which sensors are most anomalous
        anomalous_sensors = []
        if is_anomaly:
            means = self._scaler.mean_
            stds = self._scaler.scale_
            for i, col in enumerate(self._feature_names):
                if col in sensor_data:
                    z = abs((sensor_data[col] - means[i]) / max(stds[i], 0.001))
                    if z > 2.5:
                        anomalous_sensors.append({
                            "sensor": col,
                            "value": sensor_data[col],
                            "z_score": round(float(z), 2),
                        })

            anomalous_sensors.sort(key=lambda x: -x["z_score"])

        # Severity based on anomaly score
        if score < -0.3:
            severity = "CRITICAL"
        elif score < -0.1:
            severity = "HIGH"
        elif score < 0:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        return {
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": round(float(score), 4),
            "severity": severity if is_anomaly else "NORMAL",
            "anomalous_sensors": anomalous_sensors[:5],
        }

    def detect_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run anomaly detection on a DataFrame."""
        self._load()

        features = df.copy()
        for col in self._feature_names:
            if col not in features.columns:
                features[col] = 0
        features = features[self._feature_names]

        scaled = self._scaler.transform(features)
        predictions = self._model.predict(scaled)
        scores = self._model.decision_function(scaled)

        result = df.copy()
        result["is_anomaly"] = (predictions == -1).astype(int)
        result["anomaly_score"] = np.round(scores, 4)

        return result


# Singleton
anomaly_detector = AnomalyDetector()
