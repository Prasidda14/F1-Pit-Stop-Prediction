"""
dags/dag_05_evaluation.py
DAG 5 — MODEL EVALUATION
Loads test splits and trained models from Redis, computes all metrics,
logs to MLflow (same run_id as training), writes to MariaDB model_metrics_log,
generates and saves ROC curve, confusion matrices, feature importances, metric comparison.
"""

import os
import sys
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.redis_utils import get_redis_client, load_dataframe, load_object, KEYS
from utils.db_utils import get_engine, ensure_monitoring_tables

log = logging.getLogger(__name__)

default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "email_on_failure": False,
}

dag = DAG(
    dag_id="dag_05_evaluation",
    default_args=default_args,
    description="Evaluate both models, generate plots, log metrics to MLflow + MariaDB",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "evaluation"],
)

#MODELS_DIR = os.getenv("MODELS_DIR", "/home/prasidda/f1_pitstop_pipeline/models")
#PLOTS_DIR  = os.getenv("PLOTS_DIR",  "/home/prasidda/f1_pitstop_pipeline/plots")

BASE_DIR = "/home/prasidda/f1_mlops"

#MODELS_DIR = os.getenv(
  #  "MODELS_DIR",
 #   os.path.join(BASE_DIR, "models")
#)

#PLOTS_DIR = os.getenv(
  #  "PLOTS_DIR",
 #   os.path.join(BASE_DIR, "plots")
#)

#MODELS_DIR = os.getenv(
 #   "MODELS_DIR",
  #  "/home/prasidda/f1_pitstop_pipeline/models"
#)

#PLOTS_DIR = os.getenv(
 #   "PLOTS_DIR",
  #  "/home/prasidda/f1_pitstop_pipeline/plots"
#)

MODELS_DIR = os.getenv(
    "MODELS_DIR",
    "/home/prasidda/f1_mlops/models"
)

PLOTS_DIR = os.getenv(
    "PLOTS_DIR",
    "/home/prasidda/f1_mlops/plots"
)

def evaluate_models():
    """Compute all metrics for XGB and LR, save plots, log to MLflow and MariaDB."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    import mlflow
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, precision_score,
        recall_score, f1_score, confusion_matrix, roc_curve
    )
    from sqlalchemy import text

    os.makedirs(PLOTS_DIR, exist_ok=True)
    ensure_monitoring_tables()

    # Load splits and models from Redis
    client   = get_redis_client()
    X_test   = load_dataframe(client, KEYS["X_test"])
    y_test   = load_dataframe(client, KEYS["y_test"]).squeeze()
    xgb_model = load_object(client, KEYS["model_xgb"])
    lr_model  = load_object(client, KEYS["model_lr"])

    feature_names = X_test.columns.tolist()

    # Load MLflow run_id saved by training DAG
    run_id_path = os.path.join(MODELS_DIR, "mlflow_run_id.txt")
    with open(run_id_path, "r") as f:
        run_id = f.read().strip()
    log.info("Resuming MLflow run: %s", run_id)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("f1_pitstop_prediction")

    # Helper: compute full metric dict for one model
    def compute_metrics(model, X, y):
        y_pred  = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        cm      = confusion_matrix(y, y_pred)
        return {
            "roc_auc":       round(roc_auc_score(y, y_proba), 4),
            "accuracy":      round(accuracy_score(y, y_pred), 4),
            "precision_pit": round(precision_score(y, y_pred, pos_label=1, zero_division=0), 4),
            "recall_pit":    round(recall_score(y, y_pred, pos_label=1, zero_division=0), 4),
            "f1_pit":        round(f1_score(y, y_pred, pos_label=1, zero_division=0), 4),
            "_cm":           cm,
            "_proba":        y_proba,
        }

    xgb_metrics = compute_metrics(xgb_model, X_test, y_test)
    lr_metrics  = compute_metrics(lr_model,  X_test, y_test)

    log.info("XGBoost — %s", {k: v for k, v in xgb_metrics.items() if not k.startswith("_")})
    log.info("LR       — %s", {k: v for k, v in lr_metrics.items()  if not k.startswith("_")})

    # ── Plot 1: ROC Curves (both models) ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, metrics in [("XGBoost", xgb_metrics), ("Logistic Regression", lr_metrics)]:
        fpr, tpr, _ = roc_curve(y_test, metrics["_proba"])
        ax.plot(fpr, tpr, label=f"{label} (AUC={metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — F1 Pit Stop Prediction")
    ax.legend()
    roc_path = os.path.join(PLOTS_DIR, "roc_curves.png")
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Plot 2: Confusion matrices ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, label, metrics in zip(
        axes,
        ["XGBoost", "Logistic Regression"],
        [xgb_metrics, lr_metrics],
    ):
        sns.heatmap(metrics["_cm"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No Pit", "Pit"],
                    yticklabels=["No Pit", "Pit"],
                    ax=ax)
        ax.set_title(f"Confusion Matrix — {label}")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    cm_path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Plot 3: Metric comparison bar chart ───────────────────────────────────
    metric_keys = ["roc_auc", "accuracy", "precision_pit", "recall_pit", "f1_pit"]
    xgb_vals = [xgb_metrics[k] for k in metric_keys]
    lr_vals  = [lr_metrics[k]  for k in metric_keys]
    x        = range(len(metric_keys))
    fig, ax  = plt.subplots(figsize=(10, 6))
    bars_xgb = ax.bar([i - 0.2 for i in x], xgb_vals, 0.4, label="XGBoost", color="#e35a2b")
    bars_lr  = ax.bar([i + 0.2 for i in x], lr_vals,  0.4, label="Logistic Regression", color="#2b7ae3")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["ROC-AUC", "Accuracy", "Precision", "Recall", "F1"], fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Metric Comparison")
    ax.legend()
    for bar in bars_xgb:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars_lr:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    metric_bar_path = os.path.join(PLOTS_DIR, "metric_comparison.png")
    fig.savefig(metric_bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Plot 4: XGBoost feature importances ───────────────────────────────────
    importances = xgb_model.feature_importances_
    sorted_idx  = importances.argsort()[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(importances)),
           importances[sorted_idx],
           color="#e35a2b")
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels(
        [feature_names[i] for i in sorted_idx],
        rotation=45, ha="right", fontsize=9
    )
    ax.set_title("XGBoost Feature Importances")
    ax.set_ylabel("Importance")
    feat_imp_path = os.path.join(PLOTS_DIR, "feature_importances_xgb.png")
    fig.savefig(feat_imp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Log plots + metrics to MLflow (resume existing run) ───────────────────
    with mlflow.start_run(run_id=run_id):
        for path in [roc_path, cm_path, metric_bar_path, feat_imp_path]:
            mlflow.log_artifact(path)
        # Re-log final test metrics with cleaner prefix
        for k, v in xgb_metrics.items():
            if not k.startswith("_"):
                mlflow.log_metric(f"eval_xgb_{k}", v)
        for k, v in lr_metrics.items():
            if not k.startswith("_"):
                mlflow.log_metric(f"eval_lr_{k}", v)

    log.info("Plots and metrics logged to MLflow run %s", run_id)

    # ── Write metrics to MariaDB model_metrics_log ────────────────────────────
    engine = get_engine()
    with engine.connect() as conn:
        for model_name, metrics in [("xgboost", xgb_metrics), ("logistic_regression", lr_metrics)]:
            conn.execute(text("""
                INSERT INTO model_metrics_log
                    (run_timestamp, model_name, roc_auc, accuracy,
                     precision_pit, recall_pit, f1_pit, run_id)
                VALUES (NOW(), :model_name, :roc_auc, :accuracy,
                        :precision_pit, :recall_pit, :f1_pit, :run_id)
            """), {
                "model_name":    model_name,
                "roc_auc":       metrics["roc_auc"],
                "accuracy":      metrics["accuracy"],
                "precision_pit": metrics["precision_pit"],
                "recall_pit":    metrics["recall_pit"],
                "f1_pit":        metrics["f1_pit"],
                "run_id":        run_id,
            })
        conn.commit()
    log.info("Metrics written to model_metrics_log.")

    # ── Log LR coefficients ───────────────────────────────────────────────────
    coef_lines = [f"{feat}: {coef:.4f}"
                  for feat, coef in zip(feature_names, lr_model.coef_[0])]
    log.info("Logistic Regression coefficients:\n%s", "\n".join(coef_lines))


t1_evaluate = PythonOperator(
    task_id="evaluate_models",
    python_callable=evaluate_models,
    dag=dag,
)
