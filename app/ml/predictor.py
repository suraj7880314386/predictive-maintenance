"""ML Prediction Engine — loads trained models and runs inference."""

import os
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)


class PredictiveEngine:
    """Loads trained models and runs failure predictions."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self._rf_model = None
        self._xgb_model = None
        self._scaler = None
        self._feature_names = None
        self._loaded = False

    def _load_models(self):
        """Lazy-load all models."""
        if self._loaded:
            return

        try:
            self._rf_model = joblib.load(os.path.join(self.models_dir, "random_forest.joblib"))
            self._xgb_model = joblib.load(os.path.join(self.models_dir, "xgboost.joblib"))
            self._scaler = joblib.load(os.path.join(self.models_dir, "scaler.joblib"))
            self._feature_names = joblib.load(os.path.join(self.models_dir, "feature_names.joblib"))
            self._loaded = True
            logger.info("All models loaded successfully")
        except FileNotFoundError as e:
            logger.error(f"Model files not found: {e}. Run train_models.py first.")
            raise

    def predict(self, sensor_data: Dict[str, float]) -> Dict:
        """
        Predict failure probability from sensor readings.

        Args:
            sensor_data: Dict of sensor_name → value

        Returns:
            Dict with predictions from both models and ensemble
        """
        self._load_models()

        # Build feature vector
        features = pd.DataFrame([sensor_data])

        # Ensure all expected features exist (fill missing with 0)
        for col in self._feature_names:
            if col not in features.columns:
                features[col] = 0

        features = features[self._feature_names]

        # Scale
        scaled = self._scaler.transform(features)

        # Predictions
        rf_prob = self._rf_model.predict_proba(scaled)[0]
        xgb_prob = self._xgb_model.predict_proba(scaled)[0]

        # Ensemble (weighted average — XGBoost weighted higher)
        ensemble_prob = 0.4 * rf_prob[1] + 0.6 * xgb_prob[1]
        ensemble_pred = 1 if ensemble_prob >= 0.5 else 0

        # Risk level
        if ensemble_prob >= 0.8:
            risk = "CRITICAL"
        elif ensemble_prob >= 0.6:
            risk = "HIGH"
        elif ensemble_prob >= 0.3:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return {
            "failure_predicted": bool(ensemble_pred),
            "failure_probability": round(float(ensemble_prob), 4),
            "risk_level": risk,
            "rf_probability": round(float(rf_prob[1]), 4),
            "xgb_probability": round(float(xgb_prob[1]), 4),
            "model_agreement": abs(rf_prob[1] - xgb_prob[1]) < 0.15,
        }

    def predict_batch(self, sensor_df: pd.DataFrame) -> pd.DataFrame:
        """Run predictions on a DataFrame of sensor readings."""
        self._load_models()

        features = sensor_df.copy()
        for col in self._feature_names:
            if col not in features.columns:
                features[col] = 0

        features = features[self._feature_names]
        scaled = self._scaler.transform(features)

        rf_probs = self._rf_model.predict_proba(scaled)[:, 1]
        xgb_probs = self._xgb_model.predict_proba(scaled)[:, 1]
        ensemble = 0.4 * rf_probs + 0.6 * xgb_probs

        result = sensor_df.copy()
        result["failure_probability"] = np.round(ensemble, 4)
        result["failure_predicted"] = (ensemble >= 0.5).astype(int)
        result["risk_level"] = pd.cut(
            ensemble,
            bins=[-0.01, 0.3, 0.6, 0.8, 1.01],
            labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        )

        return result

    def get_feature_importance(self, top_n: int = 15) -> List[Dict]:
        """Get feature importance from XGBoost model."""
        self._load_models()

        importances = self._xgb_model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        return [
            {"feature": self._feature_names[i], "importance": round(float(importances[i]), 4)}
            for i in indices
        ]


# Singleton
predictor = PredictiveEngine()
