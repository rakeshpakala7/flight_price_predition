"""Streamlit app for flight price prediction with Indian-flag themed UI and rich visuals."""

from __future__ import annotations

import json
from datetime import date, time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.csv"

st.set_page_config(page_title="Bharat Flight Fare AI", page_icon="✈", layout="wide")


@st.cache_resource
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError("metadata.json missing. Run: python train_models.py")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_models(metadata: dict) -> dict:
    models = {}
    for model_name, model_file in metadata["model_files"].items():
        model_path = ARTIFACTS_DIR / model_file
        if model_path.exists():
            models[model_name] = joblib.load(model_path)
    if not models:
        raise FileNotFoundError("No model files found. Run: python train_models.py")
    return models


@st.cache_data
def load_metrics() -> pd.DataFrame:
    if not METRICS_PATH.exists():
        return pd.DataFrame(columns=["model", "mae", "rmse", "r2"])
    return pd.read_csv(METRICS_PATH)


def default_index(options: list[str], wanted: str) -> int:
    return options.index(wanted) if wanted in options else 0


def build_features_from_form(form_values: dict) -> pd.DataFrame:
    dep_clock: time = form_values["dep_time"]
    arr_clock: time = form_values["arr_time"]

    row = {
        "Airline": form_values["airline"],
        "Source": form_values["source"],
        "Destination": form_values["destination"],
        "Route": form_values["route"],
        "Additional_Info": form_values["additional_info"],
        "Journey_Day": form_values["journey_date"].day,
        "Journey_Month": form_values["journey_date"].month,
        "Dep_Hour": dep_clock.hour,
        "Dep_Minute": dep_clock.minute,
        "Arrival_Hour": arr_clock.hour,
        "Arrival_Minute": arr_clock.minute,
        "Duration_Minutes": form_values["duration_hours"] * 60 + form_values["duration_minutes"],
        "Total_Stops_Num": form_values["total_stops"],
    }
    return pd.DataFrame([row])


def predict_all(models: dict, input_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, mdl in models.items():
        pred = float(mdl.predict(input_df)[0])
        rows.append({"Model": name, "Predicted Price (INR)": round(max(0.0, pred), 2)})
    return pd.DataFrame(rows).sort_values("Predicted Price (INR)", ascending=False)


def build_stops_curve(model, base_row: pd.DataFrame, max_stops: int = 5) -> pd.DataFrame:
    rows = []
    for stops in range(0, max_stops + 1):
        row = base_row.copy()
        row.loc[row.index[0], "Total_Stops_Num"] = stops
        pred = float(model.predict(row)[0])
        rows.append({"Stops": stops, "Predicted Price (INR)": round(max(0.0, pred), 2)})
    return pd.DataFrame(rows)


st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 88% 14%, rgba(6,57,112,0.12), transparent 24%),
            linear-gradient(180deg, #fff7ed 0%, #ffffff 46%, #ecfdf3 100%);
    }
    .tricolor-wrap {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 14px 30px rgba(0, 52, 99, 0.18);
        border: 1px solid rgba(11, 52, 98, 0.15);
        animation: fadeSlide 0.8s ease-out;
    }
    .saffron { height: 14px; background: #ff9933; }
    .white { height: 14px; background: #ffffff; position: relative; }
    .green { height: 14px; background: #138808; }
    .chakra {
        width: 14px;
        height: 14px;
        border: 2px solid #000080;
        border-radius: 50%;
        position: absolute;
        left: 50%;
        transform: translateX(-50%);
        top: 0;
        animation: spin 2.3s linear infinite;
    }
    .hero {
        margin-top: 0.6rem;
        padding: 1rem 1.1rem;
        border-radius: 14px;
        background: linear-gradient(120deg, rgba(255,153,51,0.95), rgba(255,255,255,0.95) 45%, rgba(19,136,8,0.95));
        color: #062a4d;
        animation: fadeSlide 0.9s ease-out;
    }
    .glass {
        border-radius: 14px;
        padding: 0.8rem 1rem;
        background: rgba(255,255,255,0.78);
        border: 1px solid rgba(8, 53, 96, 0.15);
        box-shadow: 0 8px 20px rgba(14, 57, 97, 0.08);
        animation: fadeSlide 0.85s ease-out;
    }
    .fare-chip {
        border-radius: 12px;
        padding: 0.65rem 0.9rem;
        background: linear-gradient(120deg, #083b74, #0e5ca8);
        color: #ffffff;
        font-size: 1.2rem;
        font-weight: 700;
        margin: 0.2rem 0 0.6rem 0;
        animation: pulse 1.4s ease-in-out infinite;
    }
    @keyframes spin {
        0% { transform: translateX(-50%) rotate(0deg); }
        100% { transform: translateX(-50%) rotate(360deg); }
    }
    @keyframes fadeSlide {
        0% { opacity: 0; transform: translateY(8px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0% { transform: scale(1.00); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1.00); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="tricolor-wrap">
      <div class="saffron"></div>
      <div class="white"><div class="chakra"></div></div>
      <div class="green"></div>
    </div>
    <div class="hero">
      <h1 style="margin:0;">Bharat Flight Fare AI</h1>
      <p style="margin:0.35rem 0 0 0;">Live predictions from 5 ML models with visual fare insights.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    metadata = load_metadata()
    models = load_models(metadata)
except Exception as exc:
    st.error(str(exc))
    st.stop()

metrics_df = load_metrics()
options = metadata["input_options"]

with st.sidebar:
    st.header("Control Panel")
    mode = st.radio("Prediction mode", ["Single Model", "Compare All Models"], index=0)
    model_name = st.selectbox("Model", list(models.keys()))

left, right = st.columns([1.7, 1])

with left:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Flight Inputs")

    c1, c2 = st.columns(2)
    with c1:
        airline = st.selectbox("Airline", options["Airline"], index=default_index(options["Airline"], "IndiGo"))
        source = st.selectbox("Source", options["Source"], index=default_index(options["Source"], "Banglore"))
        destination = st.selectbox(
            "Destination",
            options["Destination"],
            index=default_index(options["Destination"], "Hyderabad"),
        )
        journey_date = st.date_input("Journey Date", value=date.today())

    with c2:
        route = st.selectbox("Route", options["Route"])
        additional_info = st.selectbox(
            "Additional Info",
            options["Additional_Info"],
            index=default_index(options["Additional_Info"], "No info"),
        )
        dep_time = st.time_input("Departure Time", value=time(9, 30), step=300)
        arr_time = st.time_input("Arrival Time", value=time(12, 45), step=300)

    c3, c4, c5 = st.columns(3)
    with c3:
        duration_hours = st.number_input("Duration Hours", min_value=0, max_value=30, value=2, step=1)
    with c4:
        duration_minutes = st.number_input("Duration Minutes", min_value=0, max_value=59, value=15, step=5)
    with c5:
        total_stops = st.number_input("Total Stops", min_value=0, max_value=5, value=0, step=1)

    run = st.button("Predict Price", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Model Benchmark")
    if metrics_df.empty:
        st.info("Run training first to generate benchmark metrics.")
    else:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        chart_df = metrics_df.set_index("model")[["r2"]].sort_values("r2", ascending=True)
        st.caption("R2 Score Comparison")
        st.bar_chart(chart_df)
    st.markdown("</div>", unsafe_allow_html=True)

if run:
    input_df = build_features_from_form(
        {
            "airline": airline,
            "source": source,
            "destination": destination,
            "route": route,
            "additional_info": additional_info,
            "journey_date": journey_date,
            "dep_time": dep_time,
            "arr_time": arr_time,
            "duration_hours": int(duration_hours),
            "duration_minutes": int(duration_minutes),
            "total_stops": int(total_stops),
        }
    )

    st.markdown("### Fare Output")

    if mode == "Single Model":
        model = models[model_name]
        fare = float(model.predict(input_df)[0])
        st.markdown(f'<div class="fare-chip">{model_name}: INR {max(0.0, fare):,.0f}</div>', unsafe_allow_html=True)

        sensitivity = build_stops_curve(model, input_df)
        st.caption("Stop-wise fare sensitivity")
        st.line_chart(sensitivity.set_index("Stops"))

        if not metrics_df.empty and model_name in metrics_df["model"].values:
            row = metrics_df.loc[metrics_df["model"] == model_name].iloc[0]
            k1, k2, k3 = st.columns(3)
            k1.metric("MAE", f"{row['mae']:.2f}")
            k2.metric("RMSE", f"{row['rmse']:.2f}")
            k3.metric("R2", f"{row['r2']:.4f}")
    else:
        all_preds = predict_all(models, input_df)
        st.dataframe(all_preds, use_container_width=True, hide_index=True)
        st.bar_chart(all_preds.set_index("Model"))

        best = all_preds.iloc[0]
        st.markdown(
            f'<div class="fare-chip">Highest Predicted Fare: {best["Model"]} - INR {best["Predicted Price (INR)"]:,.0f}</div>',
            unsafe_allow_html=True,
        )
