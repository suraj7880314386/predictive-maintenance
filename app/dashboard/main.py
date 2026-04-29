"""
Plotly Dash Dashboard — Predictive Maintenance Analytics

Run with: python app/dashboard/main.py
→ Open http://localhost:8050
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import dash
from dash import html, dcc, callback, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from app.ml.data_loader import load_sensor_data, calculate_kpis, get_equipment_list
from app.ml.predictor import predictor

# ─── Load Data ────────────────────────────────────────────

try:
    df = load_sensor_data()
    kpis = calculate_kpis(df)
    equipment = get_equipment_list(df)
except Exception as e:
    print(f"Error loading data: {e}")
    print("Run: python scripts/generate_data.py && python scripts/train_models.py")
    sys.exit(1)

# ─── Dash App ─────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Predictive Maintenance Dashboard",
)

# ─── KPI Cards ────────────────────────────────────────────

def kpi_card(title, value, subtitle="", color="primary"):
    return dbc.Card([
        dbc.CardBody([
            html.H6(title, className="text-muted mb-1", style={"fontSize": "0.8rem"}),
            html.H3(value, className=f"text-{color} mb-0", style={"fontWeight": "700"}),
            html.Small(subtitle, className="text-muted"),
        ])
    ], className="shadow-sm", style={"borderRadius": "12px"})


# ─── Layout ───────────────────────────────────────────────

app.layout = dbc.Container([

    # Header
    dbc.Row([
        dbc.Col([
            html.H2("🏭 Predictive Maintenance Dashboard", className="mt-3 mb-0",
                     style={"fontWeight": "700"}),
            html.P("Real-time equipment monitoring, failure prediction & anomaly detection",
                   className="text-muted mb-3"),
        ])
    ]),

    html.Hr(style={"borderColor": "#333"}),

    # KPI Row
    dbc.Row([
        dbc.Col(kpi_card("Uptime", f"{kpis['uptime_pct']}%", "System availability", "success"), md=2),
        dbc.Col(kpi_card("MTBF", f"{kpis['mtbf_hours']}h", "Mean time between failures", "info"), md=2),
        dbc.Col(kpi_card("Failure Rate", f"{kpis['failure_rate_per_1000h']}", "Per 1000 hours", "warning"), md=2),
        dbc.Col(kpi_card("Equipment", str(kpis['total_equipment']), "Active units", "primary"), md=2),
        dbc.Col(kpi_card("Active Alerts", str(kpis['active_alerts']), "Last 24 hours", "danger"), md=2),
        dbc.Col(kpi_card("Total Failures", str(kpis['total_failures']), "Historical", "secondary"), md=2),
    ], className="mb-4"),

    # Row 2: Sensor Time Series + Equipment Selector
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("📈 Sensor Time Series"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id="equipment-selector",
                                options=[{"label": e["equipment_id"], "value": e["equipment_id"]} for e in equipment],
                                value=equipment[0]["equipment_id"],
                                className="mb-2",
                                style={"color": "#000"},
                            ),
                        ], md=4),
                        dbc.Col([
                            dcc.Dropdown(
                                id="sensor-selector",
                                options=[
                                    {"label": "Temperature (°C)", "value": "temperature_c"},
                                    {"label": "Vibration (mm/s)", "value": "vibration_mm_s"},
                                    {"label": "Pressure (PSI)", "value": "pressure_psi"},
                                    {"label": "RPM", "value": "rpm"},
                                    {"label": "Power (kW)", "value": "power_kw"},
                                    {"label": "Noise (dB)", "value": "noise_db"},
                                ],
                                value="temperature_c",
                                className="mb-2",
                                style={"color": "#000"},
                            ),
                        ], md=4),
                        dbc.Col([
                            dcc.Dropdown(
                                id="time-range",
                                options=[
                                    {"label": "Last 7 days", "value": 168},
                                    {"label": "Last 30 days", "value": 720},
                                    {"label": "Last 90 days", "value": 2160},
                                ],
                                value=168,
                                style={"color": "#000"},
                            ),
                        ], md=4),
                    ]),
                    dcc.Graph(id="sensor-chart", style={"height": "350px"}),
                ]),
            ], className="shadow-sm", style={"borderRadius": "12px"}),
        ], md=8),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("🎯 Defect Type Distribution"),
                dbc.CardBody([
                    dcc.Graph(id="failure-pie", style={"height": "410px"}),
                ]),
            ], className="shadow-sm", style={"borderRadius": "12px"}),
        ], md=4),
    ], className="mb-4"),

    # Row 3: Equipment Health + Feature Importance
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("🏥 Equipment Health Map"),
                dbc.CardBody([
                    dcc.Graph(id="health-map", style={"height": "350px"}),
                ]),
            ], className="shadow-sm", style={"borderRadius": "12px"}),
        ], md=6),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("📊 Feature Importance (XGBoost)"),
                dbc.CardBody([
                    dcc.Graph(id="feature-importance", style={"height": "350px"}),
                ]),
            ], className="shadow-sm", style={"borderRadius": "12px"}),
        ], md=6),
    ], className="mb-4"),

    # Row 4: Failure Probability Timeline
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("⚠️ Failure Probability Over Time"),
                dbc.CardBody([
                    dcc.Graph(id="failure-timeline", style={"height": "300px"}),
                ]),
            ], className="shadow-sm", style={"borderRadius": "12px"}),
        ]),
    ], className="mb-4"),

], fluid=True, style={"backgroundColor": "#0E1117", "minHeight": "100vh", "padding": "20px"})


# ─── Callbacks ────────────────────────────────────────────

@callback(
    Output("sensor-chart", "figure"),
    [Input("equipment-selector", "value"),
     Input("sensor-selector", "value"),
     Input("time-range", "value")],
)
def update_sensor_chart(eq_id, sensor, hours):
    eq_df = df[df["equipment_id"] == eq_id].copy()
    cutoff = eq_df["timestamp"].max() - pd.Timedelta(hours=hours)
    eq_df = eq_df[eq_df["timestamp"] >= cutoff]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=eq_df["timestamp"], y=eq_df[sensor],
        mode="lines", name=sensor,
        line=dict(color="#00D4FF", width=1.5),
    ))

    # Mark failures
    failures = eq_df[eq_df["failure"] == 1]
    if not failures.empty:
        fig.add_trace(go.Scatter(
            x=failures["timestamp"], y=failures[sensor],
            mode="markers", name="Failure",
            marker=dict(color="red", size=8, symbol="x"),
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(orientation="h", y=1.1),
    )
    return fig


@callback(Output("failure-pie", "figure"), Input("equipment-selector", "value"))
def update_pie(_):
    failure_by_type = df.groupby("equipment_type")["failure"].sum().reset_index()
    fig = px.pie(
        failure_by_type, values="failure", names="equipment_type",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


@callback(Output("health-map", "figure"), Input("equipment-selector", "value"))
def update_health_map(_):
    latest = df.groupby("equipment_id").tail(24)
    health = latest.groupby("equipment_id").agg(
        avg_temp=("temperature_c", "mean"),
        avg_vibration=("vibration_mm_s", "mean"),
        failures=("failure", "sum"),
    ).reset_index()

    # Health score: 100 = perfect, lower = worse
    health["health_score"] = 100 - (health["failures"] * 20) - \
        ((health["avg_temp"] - 65).clip(lower=0) * 0.5) - \
        ((health["avg_vibration"] - 2.5).clip(lower=0) * 5)
    health["health_score"] = health["health_score"].clip(0, 100)

    fig = px.bar(
        health.sort_values("health_score"),
        x="health_score", y="equipment_id",
        orientation="h",
        color="health_score",
        color_continuous_scale=["#FF4444", "#FF9800", "#4CAF50"],
        range_color=[0, 100],
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=100, r=20, t=10, b=40),
        coloraxis_colorbar=dict(title="Health"),
        yaxis_title="",
        xaxis_title="Health Score",
    )
    return fig


@callback(Output("feature-importance", "figure"), Input("equipment-selector", "value"))
def update_feature_importance(_):
    try:
        importance = predictor.get_feature_importance(12)
        fi_df = pd.DataFrame(importance)

        fig = px.bar(
            fi_df, x="importance", y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="YlOrRd",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=160, r=20, t=10, b=40),
            yaxis_title="",
            showlegend=False,
        )
        return fig
    except Exception:
        return go.Figure().update_layout(
            template="plotly_dark",
            annotations=[dict(text="Train models first", showarrow=False, font=dict(size=16))],
        )


@callback(
    Output("failure-timeline", "figure"),
    [Input("equipment-selector", "value"), Input("time-range", "value")],
)
def update_failure_timeline(eq_id, hours):
    eq_df = df[df["equipment_id"] == eq_id].copy()
    cutoff = eq_df["timestamp"].max() - pd.Timedelta(hours=hours)
    eq_df = eq_df[eq_df["timestamp"] >= cutoff]

    # Simulate failure probability using simple heuristic
    eq_df["failure_prob"] = (
        (eq_df["temperature_c"] - 65).clip(lower=0) / 50 * 0.3 +
        (eq_df["vibration_mm_s"] - 2.5).clip(lower=0) / 5 * 0.4 +
        (150 - eq_df["pressure_psi"]).clip(lower=0) / 50 * 0.3
    ).clip(0, 1)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=eq_df["timestamp"], y=eq_df["failure_prob"],
        fill="tozeroy", name="Failure Probability",
        line=dict(color="#FF4B4B", width=1),
        fillcolor="rgba(255, 75, 75, 0.2)",
    ))

    # Threshold line
    fig.add_hline(y=0.5, line_dash="dash", line_color="#FF9800",
                  annotation_text="Alert Threshold (50%)")

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=20, b=40),
        yaxis=dict(title="Probability", range=[0, 1]),
    )
    return fig


# ─── Run ──────────────────────────────────────────────────

if __name__ == "__main__":
    print("Dashboard running at http://localhost:8050")
    app.run(debug=True, port=8050)
