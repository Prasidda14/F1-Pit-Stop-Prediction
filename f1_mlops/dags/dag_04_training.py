"""
dags/dag_04_training.py
DAG 4 — MODEL TRAINING
Loads preprocessed splits from Redis, trains XGBoost and Logistic Regression,
logs everything to MLflow, saves models to Redis and disk, registers XGBoost
in MLflow Model Registry as "f1_pitstop_xgb".
"""

import os
from dotenv import load_dotenv
load_dotenv("/home/prasidda/f1_mlops/.env")
import sys
import pickle
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.redis_utils import get_redis_client, load_dataframe, load_object, save_object, KEYS
from utils.redis_utils import get_redis_client, save_dataframe


log = logging.getLogger(__name__)

default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "email_on_failure": False,
}

dag = DAG(
    dag_id="dag_04_training",
    default_args=default_args,
    description="Train XGBoost and Logistic Regression, log to MLflow",
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "training"],
)

BASE_DIR = "/home/prasidda/f1_mlops"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
MLARTIFACTS_DIR = os.path.join(BASE_DIR, "mlartifacts")


def train_models():
    """
    Train both models, log params/metrics/artefacts to MLflow,
    save to Redis and disk, register XGBoost as Production model.
    """
    import mlflow
    import mlflow.sklearn
    import numpy as np
    from xgboost import XGBClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, precision_score,
        recall_score, f1_score, confusion_matrix
    )

    os.makedirs(MODELS_DIR, exist_ok=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("f1_pitstop_prediction")

    # Load splits from Redis
    client  = get_redis_client()
    X_train = load_dataframe(client, KEYS["X_train"])
    X_test  = load_dataframe(client, KEYS["X_test"])
    y_train = load_dataframe(client, KEYS["y_train"]).squeeze()
    y_test  = load_dataframe(client, KEYS["y_test"]).squeeze()
    log.info("Splits loaded — X_train: %s, X_test: %s", X_train.shape, X_test.shape)

    # Compute scale_pos_weight for XGBoost
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    log.info("scale_pos_weight = %.4f (neg=%d, pos=%d)", scale_pos_weight, neg_count, pos_count)

    xgb_params = {
        "n_estimators":      500,
        "max_depth":         6,
        "learning_rate":     0.05,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "scale_pos_weight":  scale_pos_weight,
        "reg_alpha":         0.1,
        "reg_lambda":        1.0,
        "eval_metric":       "logloss",
        "random_state":      42,
        "n_jobs":            -1,
        "use_label_encoder": False,
    }

    lr_params = {
        "C":            1.0,
        "class_weight": "balanced",
        "max_iter":     1000,
        "solver":       "lbfgs",
        "random_state": 42,
    }

    def compute_metrics(model, X, y):
        y_pred  = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        return {
            "roc_auc":       roc_auc_score(y, y_proba),
            "accuracy":      accuracy_score(y, y_pred),
            "precision_pit": precision_score(y, y_pred, pos_label=1, zero_division=0),
            "recall_pit":    recall_score(y, y_pred, pos_label=1, zero_division=0),
            "f1_pit":        f1_score(y, y_pred, pos_label=1, zero_division=0),
        }

    with mlflow.start_run(run_name=f"Training_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}") as run:
        run_id = run.info.run_id

        mlflow.set_tags({
            "project": "F1 Pit Stop Prediction",
            "stage":   "training",
            "models":  "xgboost,logistic_regression",
            "pipeline": "airflow",
        })

        log.info("MLflow run_id: %s", run_id)

        # Save run_id to disk so evaluation DAG can reuse it
        run_id_path = os.path.join(MODELS_DIR, "mlflow_run_id.txt")
        with open(run_id_path, "w") as f:
            f.write(run_id)

        # ── Train XGBoost ──────────────────────────────────────────────────────
        log.info("Training XGBoost ...")
        xgb_model = XGBClassifier(**xgb_params)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=100,
        )
        xgb_metrics = compute_metrics(xgb_model, X_test, y_test)
        log.info("XGBoost metrics: %s", xgb_metrics)

        for k, v in xgb_params.items():
            if k != "use_label_encoder":
                mlflow.log_param(f"xgb_{k}", v)
        for k, v in xgb_metrics.items():
            mlflow.log_metric(f"xgb_{k}", v)

        mlflow.sklearn.log_model(
            sk_model=xgb_model,
            artifact_path="xgb_model",
            registered_model_name="f1_pitstop_xgb",
        )

        xgb_path = os.path.join(MODELS_DIR, "xgb_model.pkl")
        with open(xgb_path, "wb") as f:
            pickle.dump(xgb_model, f)
        mlflow.log_artifact(xgb_path)

        # ── Train Logistic Regression ──────────────────────────────────────────
        log.info("Training Logistic Regression ...")
        lr_model = LogisticRegression(**lr_params)
        lr_model.fit(X_train, y_train)
        lr_metrics = compute_metrics(lr_model, X_test, y_test)
        log.info("LR metrics: %s", lr_metrics)

        for k, v in lr_params.items():
            mlflow.log_param(f"lr_{k}", v)
        for k, v in lr_metrics.items():
            mlflow.log_metric(f"lr_{k}", v)

        mlflow.sklearn.log_model(
            sk_model=lr_model,
            artifact_path="lr_model",
        )

        lr_path = os.path.join(MODELS_DIR, "lr_model.pkl")
        with open(lr_path, "wb") as f:
            pickle.dump(lr_model, f)
        mlflow.log_artifact(lr_path)

        log.info("Both models logged to MLflow run %s", run_id)

    # ── Save models to Redis ───────────────────────────────────────────────────
    save_object(client, KEYS["model_xgb"], xgb_model)
    save_object(client, KEYS["model_lr"],  lr_model)
    log.info("Models saved to Redis.")

    _promote_xgb_to_production()
    log.info("Training DAG complete.")
    
    
    client = get_redis_client()
    save_dataframe(client, "f1:reference:dataframe", X_train)


def _promote_xgb_to_production():
    """Transition the latest XGBoost model version to Production stage."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client     = MlflowClient()
    model_name = "f1_pitstop_xgb"

    versions = client.get_latest_versions(model_name)
    if not versions:
        log.warning("No versions found for model %s in registry.", model_name)
        return

    latest_version = max(versions, key=lambda v: int(v.version))
    client.transition_model_version_stage(
        name=model_name,
        version=latest_version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    log.info("Promoted %s v%s to Production.", model_name, latest_version.version)


t1_train = PythonOperator(
    task_id="train_models",
    python_callable=train_models,
    dag=dag,
)
