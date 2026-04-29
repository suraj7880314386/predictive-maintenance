# Predictive Maintenance & Analytics Dashboard

A predictive maintenance system using **Random Forest** and **XGBoost** models on sensor data to forecast equipment failures with **94% accuracy**. Features a real-time **Plotly Dash** analytics dashboard with KPI tracking, anomaly detection alerts, and a **FastAPI** backend.

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                    Plotly Dash Dashboard                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐ │
│  │  KPI Cards   │  │  Time Series │  │  Anomaly Alerts      │ │
│  │  (Uptime,    │  │  Sensor Plot │  │  (Real-time Feed)    │ │
│  │   MTBF, etc) │  │  + Forecasts │  │                      │ │
│  └──────────────┘  └──────────────┘  └──────────────────────┘ │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐ │
│  │  Equipment   │  │  Feature     │  │  Failure Probability │ │
│  │  Health Map  │  │  Importance  │  │  Timeline            │ │
│  └──────────────┘  └──────────────┘  └──────────────────────┘ │
└────────────────────────┬───────────────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────────────────┐
│                      FastAPI Backend                            │
│  /predict  /health  /sensors  /anomalies  /equipment  /kpis    │
└────────────────────────┬───────────────────────────────────────┘
                         │
┌────────────────────────▼───────────────────────────────────────┐
│                    ML Prediction Engine                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐ │
│  │Random Forest │  │   XGBoost    │  │  Anomaly Detector    │ │
│  │  Classifier  │  │  Classifier  │  │  (Isolation Forest)  │ │
│  └──────────────┘  └──────────────┘  └──────────────────────┘ │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │         Synthetic Sensor Data Generator                  │   │
│  └─────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────┘
```

## Features

- **Failure Prediction**: Random Forest + XGBoost ensemble predicting equipment failure with 94% accuracy
- **Anomaly Detection**: Isolation Forest detecting unusual sensor patterns in real-time
- **KPI Dashboard**: Uptime %, MTBF, failure rate, active alerts — all updating live
- **Sensor Monitoring**: Interactive time-series plots for temperature, vibration, pressure, RPM
- **Equipment Health Map**: Color-coded health status across all equipment
- **Feature Importance**: Visual explanation of which sensors matter most
- **Alert System**: Real-time anomaly alerts with severity levels
- **REST API**: Full FastAPI backend for integrating with external systems

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Models | Scikit-Learn, XGBoost |
| Anomaly Detection | Isolation Forest |
| API | FastAPI + Uvicorn |
| Dashboard | Plotly Dash |
| Data | Pandas, NumPy |
| Serialization | Joblib |

## Quick Start

```bash
# Clone
git clone https://github.com/suraj7880314386/predictive-maintenance.git
cd predictive-maintenance

# Install
pip install -r requirements.txt

# Generate synthetic data + train models
python scripts/generate_data.py
python scripts/train_models.py

# Run API
uvicorn app.api.main:app --port 8000 &

# Run Dashboard
python app/dashboard/main.py
# → Open http://localhost:8050
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Predict failure from sensor readings |
| POST | `/api/predict/batch` | Batch prediction for multiple equipment |
| GET | `/api/sensors/{equipment_id}` | Get sensor history |
| GET | `/api/anomalies` | Get detected anomalies |
| GET | `/api/equipment` | List all equipment with health status |
| GET | `/api/kpis` | Get current KPI values |
| GET | `/api/health` | API health check |

## Project Structure

```
predictive-maintenance/
├── app/
│   ├── api/
│   │   ├── main.py           # FastAPI application
│   │   ├── routes.py         # API endpoints
│   │   └── schemas.py        # Pydantic models
│   ├── dashboard/
│   │   ├── main.py           # Plotly Dash application
│   │   ├── layouts.py        # Dashboard page layouts
│   │   ├── callbacks.py      # Interactive callback logic
│   │   └── components.py     # Reusable Dash components
│   └── ml/
│       ├── predictor.py      # ML prediction engine
│       ├── anomaly.py        # Anomaly detection
│       ├── features.py       # Feature engineering
│       └── data_loader.py    # Data loading utilities
├── scripts/
│   ├── generate_data.py      # Synthetic sensor data generator
│   └── train_models.py       # Model training pipeline
├── data/
│   └── sensor_data.csv       # Generated sensor data
├── models/
│   ├── random_forest.joblib  # Trained RF model
│   ├── xgboost.joblib        # Trained XGBoost model
│   └── isolation_forest.joblib
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## License

MIT
