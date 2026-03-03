"""Train and persist 5 flight-price prediction models for Streamlit deployment."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data_Train.xlsx"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

TARGET_COLUMN = "Price"
MODEL_BUILDERS = {
    "Linear Regression": lambda: LinearRegression(),
    "Decision Tree": lambda: DecisionTreeRegressor(random_state=42),
    "SVR": lambda: SVR(kernel="rbf", C=100.0, gamma="scale", epsilon=0.1),
    "KNN": lambda: KNeighborsRegressor(n_neighbors=7, weights="distance"),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2,
    ),
}


def _parse_total_stops(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text == "non-stop":
        return 0.0
    match = re.search(r"(\d+)", text)
    return float(match.group(1)) if match else np.nan


def _parse_duration_minutes(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    hours_match = re.search(r"(\d+)\s*h", text)
    mins_match = re.search(r"(\d+)\s*m", text)
    hours = int(hours_match.group(1)) if hours_match else 0
    mins = int(mins_match.group(1)) if mins_match else 0
    total = hours * 60 + mins
    return float(total) if total > 0 else np.nan


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    journey_date = pd.to_datetime(data["Date_of_Journey"], dayfirst=True, errors="coerce")
    dep_time = pd.to_datetime(data["Dep_Time"], format="%H:%M", errors="coerce")

    arrival_clean = data["Arrival_Time"].astype(str).str.split().str[0]
    arrival_time = pd.to_datetime(arrival_clean, format="%H:%M", errors="coerce")

    data["Journey_Day"] = journey_date.dt.day
    data["Journey_Month"] = journey_date.dt.month
    data["Dep_Hour"] = dep_time.dt.hour
    data["Dep_Minute"] = dep_time.dt.minute
    data["Arrival_Hour"] = arrival_time.dt.hour
    data["Arrival_Minute"] = arrival_time.dt.minute
    data["Duration_Minutes"] = data["Duration"].apply(_parse_duration_minutes)
    data["Total_Stops_Num"] = data["Total_Stops"].apply(_parse_total_stops)

    drop_cols = [
        "Date_of_Journey",
        "Dep_Time",
        "Arrival_Time",
        "Duration",
        "Total_Stops",
    ]
    existing_drop_cols = [c for c in drop_cols if c in data.columns]
    data = data.drop(columns=existing_drop_cols)

    return data


def build_preprocessor(x: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = x.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = x.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def train_and_save() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw_df = pd.read_excel(DATA_PATH)
    raw_df = raw_df.dropna(subset=[TARGET_COLUMN]).copy()

    features_df = add_engineered_features(raw_df.drop(columns=[TARGET_COLUMN]))
    y = raw_df[TARGET_COLUMN].astype(float)

    x_train, x_test, y_train, y_test = train_test_split(
        features_df,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor, numeric_features, categorical_features = build_preprocessor(features_df)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_rows: list[dict[str, float | str]] = []

    for model_name, model_builder in MODEL_BUILDERS.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model_builder()),
            ]
        )

        pipeline.fit(x_train, y_train)
        preds = pipeline.predict(x_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        metrics_rows.append(
            {
                "model": model_name,
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2": round(r2, 4),
            }
        )

        safe_name = model_name.lower().replace(" ", "_")
        joblib.dump(pipeline, ARTIFACTS_DIR / f"{safe_name}.joblib")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("r2", ascending=False)
    metrics_df.to_csv(ARTIFACTS_DIR / "metrics.csv", index=False)

    input_options = {
        "Airline": sorted(raw_df["Airline"].dropna().astype(str).unique().tolist()),
        "Source": sorted(raw_df["Source"].dropna().astype(str).unique().tolist()),
        "Destination": sorted(raw_df["Destination"].dropna().astype(str).unique().tolist()),
        "Route": sorted(raw_df["Route"].dropna().astype(str).unique().tolist()),
        "Additional_Info": sorted(raw_df["Additional_Info"].dropna().astype(str).unique().tolist()),
    }

    metadata = {
        "target": TARGET_COLUMN,
        "model_files": {
            name: f"{name.lower().replace(' ', '_')}.joblib" for name in MODEL_BUILDERS
        },
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "input_options": input_options,
    }

    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Training complete. Saved artifacts to:", ARTIFACTS_DIR)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    train_and_save()
