import os
from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta

EXEC_DATE    = "2026-06-14"
AIRFLOW_HOME = os.environ.get("AIRFLOW_HOME", "/home/prasidda/f1_mlops/airflow")

default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 0,
    "email_on_failure": False,
}

with DAG(
    dag_id="All_pipeline",
    default_args=default_args,
    description="Run DAG 01→07 sequentially via airflow dags test",
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "pipeline", "orchestrator"],
) as dag:

    # shared env so every subprocess finds the right airflow home + project root
    _env = f"AIRFLOW_HOME={AIRFLOW_HOME}"

    t01 = BashOperator(
        task_id="run_01_ingestion",
        bash_command=f"{_env} airflow dags test dag_01_ingestion {EXEC_DATE}",
    )

    t02 = BashOperator(
        task_id="run_02_validation",
        bash_command=f"{_env} airflow dags test dag_02_validation {EXEC_DATE}",
    )

    t03 = BashOperator(
        task_id="run_03_preprocessing",
        bash_command=f"{_env} airflow dags test dag_03_preprocessing {EXEC_DATE}",
    )

    t04 = BashOperator(
        task_id="run_04_training",
        bash_command=f"{_env} airflow dags test dag_04_training {EXEC_DATE}",
    )

    t05 = BashOperator(
        task_id="run_05_evaluation",
        bash_command=f"{_env} airflow dags test dag_05_evaluation {EXEC_DATE}",
    )

    t06 = BashOperator(
        task_id="run_06_deployment",
        bash_command=f"{_env} airflow dags test dag_06_deployment {EXEC_DATE}",
    )

    t07 = BashOperator(
        task_id="run_07_monitoring",
        bash_command=f"{_env} airflow dags test dag_07_monitoring {EXEC_DATE}",
    )

    t01 >> t02 >> t03 >> t04 >> t05 >> t06 >> t07
