"""
dags/dag_06_deployment.py
DAG 6 — MODEL DEPLOYMENT
Loads the Production XGBoost model from MLflow Model Registry and all
preprocessing artifacts from disk, performs a smoke-test prediction,
then confirms the FastAPI container is up and serving /health.
"""

import os
from dotenv import load_dotenv
load_dotenv("/home/prasidda/f1_mlops/.env")
import sys
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

log = logging.getLogger(__name__)

default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "email_on_failure": False,
}

dag = DAG(
    dag_id="dag_06_deployment",
    default_args=default_args,
    description="Verify Production model is loaded and FastAPI health check passes",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "deployment"],
)

#MODELS_DIR = os.getenv("MODELS_DIR", "/home/prasidda/f1_pitstop_pipeline/models")
BASE_DIR = "/home/prasidda/f1_mlops"

#MODELS_DIR = os.getenv(
  #  "MODELS_DIR",
 #   os.path.join(BASE_DIR, "models")
#)

MODELS_DIR = os.getenv(
    "MODELS_DIR",
    "/home/prasidda/f1_mlops/models"
)

def verify_model_registry():
    """Confirm XGBoost Production model can be loaded from MLflow Model Registry."""
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
    from mlflow.tracking import MlflowClient
    client = MlflowClient()

    model_name = "f1_pitstop_xgb"
    prod_versions = client.get_latest_versions(model_name, stages=["Production"])

    if not prod_versions:
        raise RuntimeError(
            f"No Production version found for model '{model_name}'. "
            "Run training + evaluation DAGs first."
        )

    v = prod_versions[0]
    log.info("Production model found — name: %s | version: %s | run_id: %s",
             v.name, v.version, v.run_id)

    # Load the model to confirm it deserialises correctly
    model_uri = f"models:/{model_name}/Production"
    model     = mlflow.sklearn.load_model(model_uri)
    log.info("Model loaded successfully: %s", type(model).__name__)

    # Smoke test — predict on dummy data (14 features, all zeros)
    import numpy as np
    import pandas as pd
    feature_cols = [
        "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)", "LapTime_Delta",
        "Cumulative_Degradation", "RaceProgress", "Normalized_TyreLife", "Position_Change",
        "SC_Flag", "Compound_Ordinal", "Driver_TargetEnc", "Race_TargetEnc",
    ]
    dummy = pd.DataFrame([np.zeros(14)], columns=feature_cols)
    proba = model.predict_proba(dummy)[0][1]
    #log.info("Smoke-test prediction: pit probability = %.4f", proba)
    log.info(
    "Smoke-test prediction: pit probability = %.4f",
    float(proba),
    )

def check_fastapi_health():
    """
    Hit the FastAPI /health endpoint to confirm the container is running.
    If FastAPI is not yet started, this task will log a warning rather than
    hard-fail (the pipeline can still be used; FastAPI may be started manually).
    """
    import requests

    fastapi_url = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")
    health_url  = f"{fastapi_url}/health"

    try:
        resp = requests.get(health_url, timeout=10)
        if resp.status_code == 200:
            log.info("FastAPI health check passed: %s", resp.json())
        else:
            log.warning("FastAPI /health returned status %d: %s",
                        resp.status_code, resp.text)
    except requests.exceptions.ConnectionError:
        log.warning(
            "FastAPI is not reachable at %s. "
            "Start it with: docker compose up -d fastapi  (or uvicorn directly)",
            health_url,
        )


t1_verify_registry = PythonOperator(
    task_id="verify_model_registry",
    python_callable=verify_model_registry,
    dag=dag,
)

t2_health_check = PythonOperator(
    task_id="check_fastapi_health",
    python_callable=check_fastapi_health,
    dag=dag,
)

t1_verify_registry >> t2_health_check
