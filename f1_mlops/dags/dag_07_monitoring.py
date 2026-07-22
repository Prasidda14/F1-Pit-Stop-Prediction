"""
dags/dag_07_monitoring.py

DAG 7 — MODEL MONITORING

Loads recent predictions from MariaDB prediction_log,
computes prediction drift and feature drift,
writes summaries to pipeline_validation_log,
and logs monitoring metrics to MLflow.

EVIDENTLY CHANGES:
✓ Evidently imports moved INSIDE function — DAG loads even if evidently missing
✓ Added Evidently DataDriftPreset report on feature columns
✓ Added Evidently ClassificationPreset report on predictions
✓ Saves HTML reports to /home/prasidda/f1_mlops/reports/
✓ Logs evidently drift share to MLflow
✓ Logs evidently results to pipeline_validation_log in MariaDB
✓ Existing manual drift logic kept intact alongside evidently
"""

import os
import sys
import logging
from datetime import datetime, timedelta

import mlflow
from mlflow.tracking import MlflowClient

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.db_utils import get_engine
from utils.redis_utils import get_redis_client, load_dataframe, KEYS

log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_NAME  = "f1_pitstop_xgb"
MODEL_STAGE = "Production"

MLFLOW_URI = "sqlite:////home/prasidda/f1_mlops/mlflow.db"

PREDICTION_DRIFT_THRESHOLD = 0.10
FEATURE_DRIFT_THRESHOLD    = 0.20

REPORTS_DIR = "/home/prasidda/f1_mlops/reports"

FEATURE_COLS = [
    "LapNumber",
    "Stint",
    "TyreLife",
    "Position",
    "LapTime_s",
    "LapTime_Delta",
    "Cumulative_Degradation",
    "RaceProgress",
    "Normalized_TyreLife",
    "Position_Change",
    "SC_Flag",
    "Compound_Ordinal",
    "Driver_TargetEnc",
    "Race_TargetEnc",
]

default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "email_on_failure": False,
}

dag = DAG(
    dag_id="dag_07_monitoring",
    default_args=default_args,
    description="Monitor prediction and data drift with Evidently",
    schedule_interval="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "monitoring", "mlflow", "evidently"],
)


# ── Task 1: manual drift (unchanged from original) ────────────────────────────

def compute_drift():

    import pandas as pd
    from sqlalchemy import text

    engine = get_engine()

    # ── Get Production Model Version from MLflow Registry ─────────────────────
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()

    try:
        versions = client.get_latest_versions(MODEL_NAME, stages=[MODEL_STAGE])
        if versions:
            prod_version = versions[0].version
            prod_run_id  = versions[0].run_id
        else:
            prod_version = "unknown"
            prod_run_id  = None
    except Exception as e:
        log.warning("Unable to fetch MLflow model version: %s", e)
        prod_version = "unknown"
        prod_run_id  = None

    log.info(
        "Monitoring Production model version=%s run_id=%s",
        prod_version, prod_run_id,
    )

    # ── Load Recent Predictions ───────────────────────────────────────────────
    query = """
        SELECT *
        FROM prediction_log
        WHERE request_timestamp >= DATE_SUB(NOW(), INTERVAL 7 DAY)
        ORDER BY request_timestamp DESC
    """
    conn         = engine.raw_connection()
    recent_preds = pd.read_sql(query, conn)
    conn.close()

    if len(recent_preds) == 0:
        log.info("No recent predictions found. Skipping drift analysis.")
        return

    log.info("Loaded %d recent predictions.", len(recent_preds))

    # ── Training Prediction Baseline ──────────────────────────────────────────
    client_redis = get_redis_client()

    try:
        y_train        = load_dataframe(client_redis, KEYS["y_train"]).squeeze()
        train_pit_rate = float(y_train.mean())
    except KeyError:
        log.warning("Training labels missing from Redis. Using baseline pit rate of 0.26.")
        train_pit_rate = 0.26

    # ── Prediction Drift ──────────────────────────────────────────────────────
    recent_pit_rate = float(recent_preds["pit_prediction"].mean())
    pred_drift      = abs(recent_pit_rate - train_pit_rate)

    log.info(
        "Prediction drift | train=%.4f | recent=%.4f | drift=%.4f",
        train_pit_rate, recent_pit_rate, pred_drift,
    )

    if pred_drift > PREDICTION_DRIFT_THRESHOLD:
        log.warning(
            "PREDICTION DRIFT ALERT | drift=%.4f | threshold=%.4f",
            pred_drift, PREDICTION_DRIFT_THRESHOLD,
        )

    # ── Feature Drift (manual) ────────────────────────────────────────────────
    try:
        X_train     = load_dataframe(client_redis, KEYS["X_train"])
        train_means = X_train.mean()
    except KeyError:
        log.warning("X_train not found in Redis. Skipping manual feature drift.")
        train_means = None

    feature_drift_alerts = []

    if train_means is not None:
        col_map = {
            "LapTime_s":              "LapTime (s)",
            "Cumulative_Degradation": "Cumulative_Degradation",
        }
        for feat in FEATURE_COLS:
            log_col = col_map.get(feat, feat)
            if log_col not in recent_preds.columns:
                continue
            recent_mean    = float(recent_preds[log_col].mean())
            train_mean     = float(train_means.get(feat, 0))
            if abs(train_mean) < 1e-6:
                continue
            relative_drift = abs(recent_mean - train_mean) / abs(train_mean)
            if relative_drift > FEATURE_DRIFT_THRESHOLD:
                msg = (
                    f"{feat}: drift={relative_drift:.3f} "
                    f"(train={train_mean:.3f}, recent={recent_mean:.3f})"
                )
                feature_drift_alerts.append(msg)
                log.warning("FEATURE DRIFT ALERT: %s", msg)

    # ── Write Summary to MariaDB ──────────────────────────────────────────────
    drift_status = (
        "PASS"
        if (pred_drift <= PREDICTION_DRIFT_THRESHOLD and len(feature_drift_alerts) == 0)
        else "WARN"
    )

    drift_detail = (
        f"model_version={prod_version}; "
        f"pred_drift={pred_drift:.4f}; "
        f"feature_alerts={len(feature_drift_alerts)}"
    )

    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO pipeline_validation_log
                (run_timestamp, check_name, status, detail, row_count)
                VALUES (NOW(), 'drift_monitoring', :status, :detail, :row_count)
            """),
            {
                "status":    drift_status,
                "detail":    drift_detail,
                "row_count": len(recent_preds),
            },
        )
        conn.commit()

    # ── Log Metrics to MLflow ─────────────────────────────────────────────────
    try:
        with mlflow.start_run(run_name="dag_07_monitoring"):
            mlflow.log_metric("prediction_drift",     pred_drift)
            mlflow.log_metric("recent_pit_rate",      recent_pit_rate)
            mlflow.log_metric("training_pit_rate",    train_pit_rate)
            mlflow.log_metric("feature_drift_alerts", len(feature_drift_alerts))
            mlflow.log_metric("recent_predictions",   len(recent_preds))
            mlflow.set_tags({
                "dag":               "dag_07_monitoring",
                "model_name":        MODEL_NAME,
                "model_stage":       MODEL_STAGE,
                "model_version":     str(prod_version),
                "production_run_id": str(prod_run_id),
                "status":            drift_status,
            })
        log.info("Monitoring metrics logged to MLflow.")
    except Exception as e:
        log.warning("Failed to log metrics to MLflow: %s", e)

    log.info(
        "Drift monitoring complete | status=%s | model_version=%s",
        drift_status, prod_version,
    )


# ── Task 2: Evidently drift report ───────────────────────────────────────────

def run_evidently_monitoring():
    """
    Runs Evidently DataDriftPreset + ClassificationPreset.
    Evidently imports are INSIDE this function so DAG parses
    even if evidently is not installed.
    Requires: pip install evidently==0.4.30
    """

    # ── imports inside function — safe for DAG loader ─────────────────────────
    import pandas as pd
    from sqlalchemy import text
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, ClassificationPreset
    # ──────────────────────────────────────────────────────────────────────────

    os.makedirs(REPORTS_DIR, exist_ok=True)

    engine       = get_engine()
    client_redis = get_redis_client()

    # ── Load reference data (saved by DAG 04) ────────────────────────────────
    try:
        reference_df = load_dataframe(client_redis, "f1:reference:dataframe")
        log.info("Evidently reference data loaded — shape: %s", reference_df.shape)
    except Exception as e:
        log.warning("Could not load reference data from Redis: %s. Skipping Evidently.", e)
        return

    # ── Load current data (processed features from Redis) ────────────────────
    try:
        current_df = load_dataframe(client_redis, KEYS["X_train"])
        log.info("Evidently current data loaded — shape: %s", current_df.shape)
    except Exception as e:
        log.warning("Could not load current data from Redis: %s. Skipping Evidently.", e)
        return

    # Align columns — keep only columns present in both
    common_cols       = [c for c in reference_df.columns if c in current_df.columns]
    reference_aligned = reference_df[common_cols]
    current_aligned   = current_df[common_cols]

    # ── Data Drift Report ─────────────────────────────────────────────────────
    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(
        reference_data=reference_aligned,
        current_data=current_aligned,
    )

    drift_html_path = os.path.join(REPORTS_DIR, "evidently_drift_report.html")
    drift_report.save_html(drift_html_path)
    log.info("Evidently drift report saved → %s", drift_html_path)

    drift_result   = drift_report.as_dict()
    dataset_drift  = drift_result["metrics"][0]["result"]["dataset_drift"]
    share_drifted  = drift_result["metrics"][0]["result"]["share_of_drifted_columns"]
    n_drifted_cols = drift_result["metrics"][0]["result"]["number_of_drifted_columns"]

    log.info(
        "Evidently DataDrift | dataset_drift=%s | share_drifted=%.3f | n_drifted_cols=%d",
        dataset_drift, share_drifted, n_drifted_cols,
    )

    # ── Classification Report (only if PitNextLap column exists) ─────────────
    if "PitNextLap" in reference_df.columns and "PitNextLap" in current_df.columns:
        clf_report = Report(metrics=[ClassificationPreset()])
        clf_report.run(
            reference_data=reference_df,
            current_data=current_df,
        )
        clf_html_path = os.path.join(REPORTS_DIR, "evidently_classification_report.html")
        clf_report.save_html(clf_html_path)
        log.info("Evidently classification report saved → %s", clf_html_path)
    else:
        log.info("PitNextLap not in current data — skipping ClassificationPreset.")

    # ── Log Evidently results to MariaDB ──────────────────────────────────────
    evidently_status = "WARN" if dataset_drift else "PASS"
    evidently_detail = (
        f"dataset_drift={dataset_drift}; "
        f"share_drifted={share_drifted:.3f}; "
        f"n_drifted_cols={n_drifted_cols}; "
        f"report={drift_html_path}"
    )

    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO pipeline_validation_log
                (run_timestamp, check_name, status, detail, row_count)
                VALUES (NOW(), 'evidently_drift', :status, :detail, :row_count)
            """),
            {
                "status":    evidently_status,
                "detail":    evidently_detail,
                "row_count": len(current_aligned),
            },
        )
        conn.commit()

    log.info("Evidently results written to pipeline_validation_log.")

    # ── Log Evidently metrics to MLflow ───────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_URI)
    try:
        with mlflow.start_run(run_name="dag_07_evidently_monitoring"):
            mlflow.log_metric("evidently_share_drifted",  share_drifted)
            mlflow.log_metric("evidently_n_drifted_cols", n_drifted_cols)
            mlflow.log_metric("evidently_dataset_drift",  int(dataset_drift))
            mlflow.log_artifact(drift_html_path)
            mlflow.set_tags({
                "dag":    "dag_07_monitoring",
                "tool":   "evidently",
                "status": evidently_status,
            })
        log.info("Evidently metrics logged to MLflow.")
    except Exception as e:
        log.warning("Failed to log Evidently metrics to MLflow: %s", e)

    log.info(
        "Evidently monitoring complete | status=%s | dataset_drift=%s | share_drifted=%.3f",
        evidently_status, dataset_drift, share_drifted,
    )


# ── Wire tasks: manual drift first → then evidently ──────────────────────────

t1_drift = PythonOperator(
    task_id="compute_drift",
    python_callable=compute_drift,
    dag=dag,
)

t2_evidently = PythonOperator(
    task_id="run_evidently_monitoring",
    python_callable=run_evidently_monitoring,
    dag=dag,
)

t1_drift >> t2_evidently
