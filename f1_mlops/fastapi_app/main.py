"""
fastapi_app/main.py
FastAPI service for F1 Pit Stop prediction.

Endpoints:
  POST /predict  — single lap features → pit probability + binary prediction
  GET  /metrics  — latest evaluation metrics from MariaDB
  GET  /health   — service status + loaded model version

Model is loaded from MLflow Model Registry (stage=Production).
Every prediction is logged to MariaDB prediction_log.
Drift summary is included in /metrics.
"""

import os
from urllib.parse import quote
import pickle
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pymysql
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

load_dotenv("/home/prasidda/f1_mlops/.env")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MLFLOW_URI     = os.getenv("MLFLOW_TRACKING_URI")
MODEL_NAME     = "f1_pitstop_xgb"
MODEL_STAGE    = "Production"
ARTIFACTS_DIR  = os.getenv("ARTIFACTS_DIR", "/home/prasidda/f1_pitstop_pipeline/models")

DB_URL = (
    f"mysql+pymysql://{os.getenv('MARIADB_USER','student')}:"
    f"{quote(os.environ['MARIADB_PASSWORD'], safe='')}@"
    f"{os.getenv('MARIADB_HOST','127.0.0.1')}:"
    f"{os.getenv('MARIADB_PORT','3306')}/"
    f"{os.getenv('MARIADB_DATABASE','F1_PitStop')}?charset=utf8mb4"
)

FEATURE_COLS = [
    "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)", "LapTime_Delta",
    "Cumulative_Degradation", "RaceProgress", "Normalized_TyreLife", "Position_Change",
    "SC_Flag", "Compound_Ordinal", "Driver_TargetEnc", "Race_TargetEnc",
]

# App-level state
app_state: dict = {}


# --------------------------------------------------------------------------- #
# Lifespan — load model and artifacts on startup
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and preprocessing artifacts once at startup."""
    log.info("Loading Production model from MLflow Registry ...")
    mlflow.set_tracking_uri(MLFLOW_URI)

    model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    try:
        model = mlflow.sklearn.load_model(model_uri)
        log.info("Model loaded: %s", type(model).__name__)
    except Exception as e:
        log.error("Failed to load model from MLflow: %s", e)
        raise RuntimeError(f"Cannot load model from {model_uri}: {e}") from e

    # Get model version metadata
    from mlflow.tracking import MlflowClient
    client   = MlflowClient()
    versions = client.get_latest_versions(MODEL_NAME, stages=[MODEL_STAGE])
    model_version = versions[0].version if versions else "unknown"

    # Load preprocessing artifacts from disk
    artifacts = {}
    artifact_files = {
        "scaler":        "scaler.pkl",
        "encoder":       "ordinal_encoder.pkl",
        "driver_map":    "driver_target_enc.pkl",
        "race_map":      "race_target_enc.pkl",
        "global_means":  "global_means.pkl",
    }
    for key, fname in artifact_files.items():
        path = os.path.join(ARTIFACTS_DIR, fname)
        with open(path, "rb") as f:
            artifacts[key] = pickle.load(f)
        log.info("Loaded artifact: %s from %s", key, path)

    # SQLAlchemy engine
    engine = create_engine(DB_URL, pool_pre_ping=True, pool_recycle=3600)

    app_state.update({
        "model":         model,
        "model_version": model_version,
        "engine":        engine,
        **artifacts,
    })
    log.info("FastAPI startup complete. Model version: %s", model_version)
    yield
    # Cleanup on shutdown
    log.info("FastAPI shutting down.")


app = FastAPI(
    title="F1 Pit Stop Prediction API",
    description="Predicts whether a driver will pit at the end of this lap.",
    version="1.0.0",
    lifespan=lifespan,
)

# --------------------------------------------------------------------------- #
# Request / Response schemas
# --------------------------------------------------------------------------- #

class LapFeatures(BaseModel):
    """Raw input from the user — includes string Driver and Race for encoding."""
    Driver:                 str
    Race:                   str
    Compound:               str   = Field(..., description="SOFT/MEDIUM/HARD/INTERMEDIATE/WET")
    LapNumber:              float
    Stint:                  float
    TyreLife:               float
    Position:               float
    LapTime_s:              float = Field(..., alias="LapTime (s)")
    LapTime_Delta:          float
    Cumulative_Degradation: float
    RaceProgress:           float
    Normalized_TyreLife:    float
    Position_Change:        float
    SC_Flag:                Optional[int] = 0

    class Config:
        populate_by_name = True


class PredictionResponse(BaseModel):
    pit_probability: float
    pit_prediction:  int
    model_version:   str


# --------------------------------------------------------------------------- #
# Helper: preprocess a single row for inference
# --------------------------------------------------------------------------- #

COMPOUND_ORDER = ["wet", "intermediate", "hard", "medium", "soft"]

SCALE_COLS = [
    "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)",
    "LapTime_Delta", "Cumulative_Degradation", "RaceProgress",
    "Normalized_TyreLife", "Position_Change",
]


def preprocess_single(lap: LapFeatures) -> pd.DataFrame:
    """Apply identical preprocessing steps to a single inference row."""
    # Text clean — same as training pipeline
    driver   = lap.Driver.lower().strip().replace(" ", "_").replace("-", "_")
    race     = lap.Race.lower().strip().replace(" ", "_").replace("-", "_")
    compound = lap.Compound.lower().strip().replace(" ", "_").replace("-", "_")

    # Ordinal encode Compound
    if compound not in COMPOUND_ORDER:
        compound = "hard"
    compound_ordinal = float(COMPOUND_ORDER.index(compound))

    # Target encode Driver and Race
    driver_map     = app_state["driver_map"]
    race_map       = app_state["race_map"]
    global_means   = app_state["global_means"]
    driver_enc     = driver_map.get(driver, global_means["driver_global_mean"])
    race_enc       = race_map.get(race,   global_means["race_global_mean"])

    # Build feature row in exact training column order
    row = {
        "LapNumber":              lap.LapNumber,
        "Stint":                  lap.Stint,
        "TyreLife":               lap.TyreLife,
        "Position":               lap.Position,
        "LapTime (s)":            lap.LapTime_s,
        "LapTime_Delta":          lap.LapTime_Delta,
        "Cumulative_Degradation": lap.Cumulative_Degradation,
        "RaceProgress":           lap.RaceProgress,
        "Normalized_TyreLife":    lap.Normalized_TyreLife,
        "Position_Change":        lap.Position_Change,
        "SC_Flag":                float(lap.SC_Flag),
        "Compound_Ordinal":       compound_ordinal,
        "Driver_TargetEnc":       driver_enc,
        "Race_TargetEnc":         race_enc,
    }
    df = pd.DataFrame([row], columns=FEATURE_COLS)

    # Apply clipping (same thresholds as training)
    df["LapTime (s)"]             = df["LapTime (s)"].clip(upper=130)
    df["LapTime_Delta"]           = df["LapTime_Delta"].clip(lower=-30, upper=30)
    df["Cumulative_Degradation"]  = df["Cumulative_Degradation"].clip(lower=-150, upper=150)

    # RobustScaler — fit was on training data
    scaler = app_state["scaler"]
    df[SCALE_COLS] = scaler.transform(df[SCALE_COLS])

    return df


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.post("/predict", response_model=PredictionResponse)
def predict(lap: LapFeatures):
    """Return pit probability and binary prediction for a single lap."""
    try:
        X        = preprocess_single(lap)
        model    = app_state["model"]
        proba    = float(model.predict_proba(X)[0][1])
        pred     = int(model.predict(X)[0])
        version  = app_state["model_version"]
    except Exception as e:
        log.error("Prediction error: %s", e)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # Log to MariaDB prediction_log
    try:
        engine = app_state["engine"]
        with engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO prediction_log (
                    request_timestamp,
                    LapNumber, Stint, TyreLife, Position, LapTime_s,
                    LapTime_Delta, Cumulative_Degradation, RaceProgress,
                    Normalized_TyreLife, Position_Change, SC_Flag,
                    Compound_Ordinal, Driver_TargetEnc, Race_TargetEnc,
                    pit_probability, pit_prediction, model_version
                ) VALUES (
                    NOW(),
                    :LapNumber, :Stint, :TyreLife, :Position, :LapTime_s,
                    :LapTime_Delta, :Cumulative_Degradation, :RaceProgress,
                    :Normalized_TyreLife, :Position_Change, :SC_Flag,
                    :Compound_Ordinal, :Driver_TargetEnc, :Race_TargetEnc,
                    :pit_probability, :pit_prediction, :model_version
                )
            """), {
                "LapNumber":              lap.LapNumber,
                "Stint":                  lap.Stint,
                "TyreLife":               lap.TyreLife,
                "Position":               lap.Position,
                "LapTime_s":              lap.LapTime_s,
                "LapTime_Delta":          lap.LapTime_Delta,
                "Cumulative_Degradation": lap.Cumulative_Degradation,
                "RaceProgress":           lap.RaceProgress,
                "Normalized_TyreLife":    lap.Normalized_TyreLife,
                "Position_Change":        lap.Position_Change,
                "SC_Flag":                lap.SC_Flag,
                "Compound_Ordinal":       float(COMPOUND_ORDER.index(
                                              lap.Compound.lower() if lap.Compound.lower()
                                              in COMPOUND_ORDER else "hard"
                                          )),
                "Driver_TargetEnc":       app_state["driver_map"].get(
                                              lap.Driver.lower(),
                                              app_state["global_means"]["driver_global_mean"]
                                          ),
                "Race_TargetEnc":         app_state["race_map"].get(
                                              lap.Race.lower(),
                                              app_state["global_means"]["race_global_mean"]
                                          ),
                "pit_probability":        proba,
                "pit_prediction":         pred,
                "model_version":          version,
            })
            conn.commit()
    except Exception as db_err:
        log.warning("Failed to log prediction to DB: %s", db_err)

    return PredictionResponse(
        pit_probability=round(proba, 4),
        pit_prediction=pred,
        model_version=version,
    )


@app.get("/metrics")
def get_metrics():
    """Return the latest evaluation metrics for both models from MariaDB, plus drift summary."""
    engine = app_state["engine"]
    try:
        # Latest metrics per model
        metrics_df = pd.read_sql("""
            SELECT m1.*
            FROM model_metrics_log m1
            INNER JOIN (
                SELECT model_name, MAX(run_timestamp) AS latest
                FROM model_metrics_log
                GROUP BY model_name
            ) m2 ON m1.model_name = m2.model_name AND m1.run_timestamp = m2.latest
        """, engine)

        # Latest drift check
        drift_df = pd.read_sql("""
            SELECT status, detail, run_timestamp
            FROM pipeline_validation_log
            WHERE check_name = 'drift_monitoring'
            ORDER BY run_timestamp DESC
            LIMIT 1
        """, engine)

        metrics_out = metrics_df.drop(columns=["id"], errors="ignore").to_dict(orient="records")
        drift_out   = drift_df.to_dict(orient="records")

        return {"model_metrics": metrics_out, "drift_summary": drift_out}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB query failed: {e}")


@app.get("/health")
def health():
    """Return service status and loaded model version."""
    model_version = app_state.get("model_version", "unknown")
    model_loaded  = app_state.get("model") is not None
    return {
        "status":        "ok" if model_loaded else "degraded",
        "model_name":    MODEL_NAME,
        "model_stage":   MODEL_STAGE,
        "model_version": model_version,
        "service":       "f1-pitstop-api",
    }
