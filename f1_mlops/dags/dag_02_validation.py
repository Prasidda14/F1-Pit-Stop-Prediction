"""
dags/dag_02_validation.py

DAG 2 — DATA VALIDATION

Loads the raw DataFrame from Redis, runs data quality checks,
logs results to MariaDB, and fails if critical checks fail.
"""

import os
import sys
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.redis_utils import get_redis_client, load_dataframe, KEYS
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
    dag_id="dag_02_validation",
    default_args=default_args,
    description="Validate raw F1 DataFrame loaded from Redis",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "validation"],
)


def validate_data():
    """
    Run validation checks against the Redis dataset and
    log all results into MariaDB.
    """

    from sqlalchemy import text

    EXPECTED_ROWS = 101371
    EXPECTED_COMPOUND_NULLS = 66
    MAX_REASONABLE_LAPTIME = 2600.0

    ensure_monitoring_tables()

    client = get_redis_client()
    df = load_dataframe(client, KEYS["raw"])

    log.info("Loaded %d rows from Redis", len(df))

    engine = get_engine()
    results = []

    def log_check(name, passed, detail, row_count=None):
        status = "PASS" if passed else "FAIL"

        results.append(
            (name, status, detail, row_count)
        )

        level = logging.INFO if passed else logging.WARNING

        log.log(
            level,
            "[%s] %s - %s",
            status,
            name,
            detail,
        )

    # --------------------------------------------------
    # 1. Row count
    # --------------------------------------------------
    n_rows = len(df)

    log_check(
        "row_count",
        n_rows == EXPECTED_ROWS,
        f"Got {n_rows}, expected {EXPECTED_ROWS}",
        n_rows,
    )

    # --------------------------------------------------
    # 2. Column presence
    # --------------------------------------------------
    expected_cols = [
        "Driver",
        "LapNumber",
        "Compound",
        "Stint",
        "TyreLife",
        "Position",
        "LapTime (s)",
        "Race",
        "Year",
        "LapTime_Delta",
        "Cumulative_Degradation",
        "PitStop",
        "PitNextLap",
        "RaceProgress",
        "Normalized_TyreLife",
        "Position_Change",
    ]

    missing_cols = [
        c for c in expected_cols
        if c not in df.columns
    ]

    log_check(
        "column_presence",
        len(missing_cols) == 0,
        (
            f"Missing columns: {missing_cols}"
            if missing_cols
            else "All expected columns present"
        ),
    )

    # --------------------------------------------------
    # 3. Null checks
    # --------------------------------------------------
    null_counts = df.isnull().sum()

    compound_nulls = int(
        null_counts.get("Compound", 0)
    )

    other_nulls = {
        col: int(cnt)
        for col, cnt in null_counts.items()
        if col != "Compound" and cnt > 0
    }

    log_check(
        "compound_nulls",
        compound_nulls == EXPECTED_COMPOUND_NULLS,
        (
            f"Compound null count: {compound_nulls} "
            f"(expected {EXPECTED_COMPOUND_NULLS})"
        ),
    )

    log_check(
        "other_column_nulls",
        len(other_nulls) == 0,
        (
            f"Unexpected nulls: {other_nulls}"
            if other_nulls
            else "No unexpected nulls"
        ),
    )

    # --------------------------------------------------
    # 4. PitStop binary
    # --------------------------------------------------
    pitstop_vals = set(
        df["PitStop"].dropna().unique()
    )

    log_check(
        "pitstop_binary",
        pitstop_vals <= {0, 1},
        f"Unique PitStop values: {pitstop_vals}",
    )

    # --------------------------------------------------
    # 5. LapTime range
    # --------------------------------------------------
    lt_min = float(df["LapTime (s)"].min())
    lt_max = float(df["LapTime (s)"].max())

    log_check(
        "laptime_range",
        (
            lt_min >= 60
            and lt_max <= MAX_REASONABLE_LAPTIME
        ),
        (
            f"LapTime range: "
            f"[{lt_min:.2f}, {lt_max:.2f}] "
            f"(expected 60–{MAX_REASONABLE_LAPTIME:.0f})"
        ),
    )

    # --------------------------------------------------
    # 6. Position range
    # --------------------------------------------------
    pos_min = int(df["Position"].min())
    pos_max = int(df["Position"].max())

    log_check(
        "position_range",
        (
            pos_min >= 1
            and pos_max <= 20
        ),
        f"Position range: [{pos_min}, {pos_max}]",
    )

    # --------------------------------------------------
    # 7. TyreLife positive
    # --------------------------------------------------
    tl_min = float(df["TyreLife"].min())

    log_check(
        "tyrelife_positive",
        tl_min > 0,
        f"Minimum TyreLife: {tl_min}",
    )

    # --------------------------------------------------
    # 8. RaceProgress range
    # --------------------------------------------------
    rp_min = float(df["RaceProgress"].min())
    rp_max = float(df["RaceProgress"].max())

    log_check(
        "raceprogress_range",
        (
            rp_min >= 0
            and rp_max <= 1
        ),
        f"RaceProgress range: [{rp_min:.3f}, {rp_max:.3f}]",
    )

    # --------------------------------------------------
    # 9. Normalized_TyreLife range
    # --------------------------------------------------
    ntl_min = float(
        df["Normalized_TyreLife"].min()
    )

    ntl_max = float(
        df["Normalized_TyreLife"].max()
    )

    log_check(
        "norm_tyrelife_range",
        (
            ntl_min >= 0
            and ntl_max <= 1
        ),
        (
            f"Normalized_TyreLife range: "
            f"[{ntl_min:.3f}, {ntl_max:.3f}]"
        ),
    )

    # --------------------------------------------------
    # 10. Compound values
    # --------------------------------------------------
    valid_compounds = {
        "SOFT",
        "MEDIUM",
        "HARD",
        "INTERMEDIATE",
        "WET",
    }

    actual_compounds = set(
        df["Compound"]
        .dropna()
        .astype(str)
        .str.upper()
        .unique()
    )

    invalid_compounds = (
        actual_compounds
        - valid_compounds
    )

    log_check(
        "compound_values",
        len(invalid_compounds) == 0,
        (
            f"Invalid compounds: {invalid_compounds}"
            if invalid_compounds
            else f"Valid compounds: {actual_compounds}"
        ),
    )

    # --------------------------------------------------
    # Write validation results
    # --------------------------------------------------
    with engine.connect() as conn:

        for (
            check_name,
            status,
            detail,
            row_count,
        ) in results:

            conn.execute(
                text(
                    """
                    INSERT INTO pipeline_validation_log
                    (
                        run_timestamp,
                        check_name,
                        status,
                        detail,
                        row_count
                    )
                    VALUES
                    (
                        NOW(),
                        :check_name,
                        :status,
                        :detail,
                        :row_count
                    )
                    """
                ),
                {
                    "check_name": check_name,
                    "status": status,
                    "detail": detail,
                    "row_count": row_count,
                },
            )

        conn.commit()

    log.info(
        "Validation results written to MariaDB"
    )

    # --------------------------------------------------
    # Fail DAG if any checks failed
    # --------------------------------------------------
    failures = [
        check_name
        for (
            check_name,
            status,
            _,
            _,
        ) in results
        if status == "FAIL"
    ]

    if failures:
        raise RuntimeError(
            f"Validation failed: {failures}"
        )

    log.info("All validation checks passed.")


t1_validate = PythonOperator(
    task_id="validate_data",
    python_callable=validate_data,
    dag=dag,
)
