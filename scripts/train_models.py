"""
Model Training Pipeline
Trains Random Forest, XGBoost, and Isolation Forest models.

Usage: python scripts/train_models.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.ml.features import prepare_train_data, SENSOR_COLUMNS


def train_models(data_path: str = "data/sensor_data.csv"):
    """Full training pipeline."""
    print("=" * 60)
    print("  Predictive Maintenance — Model Training")
    print("=" * 60)

    # ─── Load Data ────────────────────────────────────
    print("\n📂 Loading data...")
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    print(f"   Records: {len(df):,}")
    print(f"   Failure rate: {df['failure'].mean() * 100:.2f}%")

    # ─── Feature Engineering ──────────────────────────
    print("\n🔧 Engineering features...")
    X, y, feature_names = prepare_train_data(df)
    print(f"   Features: {len(feature_names)}")
    print(f"   Samples: {len(X):,}")

    # ─── Train/Test Split ─────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📊 Split: {len(X_train):,} train / {len(X_test):,} test")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)

    # ─── Random Forest ────────────────────────────────
    print("\n🌲 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_scaled, y_train)

    rf_preds = rf.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_f1 = f1_score(y_test, rf_preds)

    print(f"   Accuracy:  {rf_acc:.4f}")
    print(f"   F1 Score:  {rf_f1:.4f}")
    print(f"   Precision: {precision_score(y_test, rf_preds):.4f}")
    print(f"   Recall:    {recall_score(y_test, rf_preds):.4f}")

    joblib.dump(rf, "models/random_forest.joblib")

    # ─── XGBoost ──────────────────────────────────────
    print("\n🚀 Training XGBoost...")

    # Calculate scale_pos_weight for imbalanced data
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / max(pos_count, 1)

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    xgb.fit(
        X_train_scaled, y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False,
    )

    xgb_preds = xgb.predict(X_test_scaled)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    xgb_f1 = f1_score(y_test, xgb_preds)

    print(f"   Accuracy:  {xgb_acc:.4f}")
    print(f"   F1 Score:  {xgb_f1:.4f}")
    print(f"   Precision: {precision_score(y_test, xgb_preds):.4f}")
    print(f"   Recall:    {recall_score(y_test, xgb_preds):.4f}")

    joblib.dump(xgb, "models/xgboost.joblib")

    # ─── Isolation Forest (Anomaly Detection) ─────────
    print("\n🔍 Training Isolation Forest (Anomaly Detection)...")

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_scaled)

    joblib.dump(iso_forest, "models/isolation_forest.joblib")
    print("   Anomaly detector trained")

    # ─── Save Scaler & Feature Names ──────────────────
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump(feature_names, "models/feature_names.joblib")

    # ─── Feature Importance ───────────────────────────
    print("\n📊 Top 10 Feature Importances (XGBoost):")
    importances = pd.Series(xgb.feature_importances_, index=feature_names)
    top_features = importances.nlargest(10)
    for feat, imp in top_features.items():
        bar = "█" * int(imp * 100)
        print(f"   {feat:35s} {imp:.4f} {bar}")

    # ─── Summary ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Random Forest Accuracy: {rf_acc:.4f}")
    print(f"  XGBoost Accuracy:       {xgb_acc:.4f}")
    print(f"  Best Model:             {'XGBoost' if xgb_acc > rf_acc else 'Random Forest'}")
    print(f"  Models saved to:        models/")
    print("=" * 60)

    return {
        "rf_accuracy": rf_acc,
        "xgb_accuracy": xgb_acc,
        "rf_f1": rf_f1,
        "xgb_f1": xgb_f1,
    }


if __name__ == "__main__":
    train_models()
