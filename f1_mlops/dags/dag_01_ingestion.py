"""
dags/dag_01_ingestion.py
DAG 1 — DATA INGESTION
Starts Docker containers, loads f1_strategy_dataset_v4.csv into the MariaDB
star schema (dim_driver, dim_race, dim_compound, dim_season, fact_lap),
then reads the star-schema tables back via a JOIN query and stores the
reconstructed DataFrame in Redis under f1:raw:dataframe.
"""

import subprocess
import os
import sys
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# Make project root importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.redis_utils import get_redis_client, save_dataframe, KEYS
from utils.db_utils import get_engine

log = logging.getLogger(__name__)

# Path to the source CSV (lives alongside the DAGs)
CSV_PATH = os.path.join(os.path.dirname(__file__), "f1_strategy_dataset_v4.csv")

# ── Default args ──────────────────────────────────────────────────────────────
default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "email_on_failure": False,
}

# ── DAG definition ────────────────────────────────────────────────────────────
dag = DAG(
    dag_id="dag_01_ingestion",
    default_args=default_args,
    description="Start Docker containers, load CSV into MariaDB star schema, cache joined data in Redis",
    schedule_interval=None,          # triggered manually
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "ingestion"],
)

# ── Task 1: Start Docker containers ──────────────────────────────────────────
def start_docker_containers():
    """Start mcs_container (MariaDB) and myredis if they are not already running."""
    containers = ["mcs_container", "myredis"]
    for container in containers:
        result = subprocess.run(
            ["docker", "start", container],
            capture_output=True, text=True
        )
        log.info("docker start %s → stdout: %s | stderr: %s",
                 container, result.stdout.strip(), result.stderr.strip())
        if result.returncode != 0:
            raise RuntimeError(f"Failed to start container {container}: {result.stderr}")

    # Give containers a moment to become ready
    import time
    log.info("Waiting 10 s for containers to become ready ...")
    time.sleep(10)
    log.info("Docker containers started successfully.")


# ── Task 2: Load CSV into the star schema ─────────────────────────────────────
def load_csv_to_star_schema():
    """
    Read f1_strategy_dataset_v4.csv, populate dim_driver, dim_race, dim_compound,
    dim_season, and fact_lap. Idempotent: truncates fact_lap + dims before reload
    so re-running this task does not create duplicate rows.
    """
    import pandas as pd
    from sqlalchemy import text

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found at {CSV_PATH}")

    log.info("Reading CSV from %s ...", CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    log.info("Loaded %d rows from CSV.", len(df))

    engine = get_engine()

    with engine.begin() as conn:
        # Clear existing data (FK-safe order: fact first, then dims)
        log.info("Truncating existing star-schema data ...")
        conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        conn.execute(text("TRUNCATE TABLE fact_lap"))
        conn.execute(text("TRUNCATE TABLE dim_driver"))
        conn.execute(text("TRUNCATE TABLE dim_race"))
        conn.execute(text("TRUNCATE TABLE dim_compound"))
        conn.execute(text("TRUNCATE TABLE dim_season"))
        conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))

        # ── dim_driver ──────────────────────────────────────────────────────
        drivers = sorted(df["Driver"].dropna().unique().tolist())
        for drv in drivers:
            conn.execute(
                text("INSERT INTO dim_driver (Driver) VALUES (:drv)"),
                {"drv": drv},
            )
        driver_map = {
            row[0]: row[1]
            for row in conn.execute(text("SELECT Driver, driver_id FROM dim_driver"))
        }
        log.info("Inserted %d drivers.", len(driver_map))

        # ── dim_season ──────────────────────────────────────────────────────
        years = sorted(df["Year"].dropna().unique().tolist())
        for yr in years:
            conn.execute(
                text("INSERT INTO dim_season (year) VALUES (:yr)"),
                {"yr": int(yr)},
            )
        season_map = {
            row[0]: row[1]
            for row in conn.execute(text("SELECT year, season_id FROM dim_season"))
        }
        log.info("Inserted %d seasons.", len(season_map))

        # ── dim_race (unique on race_name + year) ──────────────────────────
        race_pairs = (
            df[["Race", "Year"]]
            .dropna()
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        for race_name, year in race_pairs:
            conn.execute(
                text("INSERT INTO dim_race (race_name, year) VALUES (:rn, :yr)"),
                {"rn": race_name, "yr": int(year)},
            )
        race_map = {
            (row[0], row[1]): row[2]
            for row in conn.execute(text("SELECT race_name, year, race_id FROM dim_race"))
        }
        log.info("Inserted %d races.", len(race_map))

        # ── dim_compound (Compound can be NaN) ─────────────────────────────
        compounds = sorted(df["Compound"].dropna().unique().tolist())
        for cmp_name in compounds:
            conn.execute(
                text("INSERT INTO dim_compound (compound_name) VALUES (:cn)"),
                {"cn": cmp_name},
            )
        compound_map = {
            row[0]: row[1]
            for row in conn.execute(text("SELECT compound_name, compound_id FROM dim_compound"))
        }
        log.info("Inserted %d compounds.", len(compound_map))

        # ── fact_lap ────────────────────────────────────────────────────────
        log.info("Building fact_lap rows ...")
        records = []
        # Use to_dict("records") instead of itertuples() — itertuples() mangles
        # column names with spaces/parens (e.g. "LapTime (s)") into unpredictable
        # attrs like "_6", which is fragile across pandas versions/column order.
        for row in df.to_dict("records"):
            compound_val = row["Compound"]
            records.append({
                "driver_id": driver_map[row["Driver"]],
                "race_id": race_map[(row["Race"], row["Year"])],
                "compound_id": compound_map.get(compound_val) if pd.notna(compound_val) else None,
                "season_id": season_map[row["Year"]],
                "lap_number": int(row["LapNumber"]),
                "stint": int(row["Stint"]),
                "tyre_life": int(row["TyreLife"]),
                "position": int(row["Position"]),
                "lap_time_s": float(row["LapTime (s)"]),
                "lap_time_delta": float(row["LapTime_Delta"]),
                "cumulative_degradation": float(row["Cumulative_Degradation"]),
                "pit_stop": bool(row["PitStop"]),
                "pit_next_lap": bool(row["PitNextLap"]),
                "race_progress": float(row["RaceProgress"]),
                "normalized_tyre_life": float(row["Normalized_TyreLife"]),
                "position_change": int(row["Position_Change"]),
            })

        insert_sql = text("""
            INSERT INTO fact_lap (
                driver_id, race_id, compound_id, season_id,
                lap_number, stint, tyre_life, position,
                lap_time_s, lap_time_delta, cumulative_degradation,
                pit_stop, pit_next_lap, race_progress,
                normalized_tyre_life, position_change
            ) VALUES (
                :driver_id, :race_id, :compound_id, :season_id,
                :lap_number, :stint, :tyre_life, :position,
                :lap_time_s, :lap_time_delta, :cumulative_degradation,
                :pit_stop, :pit_next_lap, :race_progress,
                :normalized_tyre_life, :position_change
            )
        """)

        batch_size = 5000
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            conn.execute(insert_sql, batch)
            log.info("Inserted fact_lap rows %d–%d", i, i + len(batch))

    log.info("CSV successfully loaded into star schema (%d fact_lap rows).", len(records))


# ── Task 3: Read star schema + store in Redis ─────────────────────────────────
def ingest_to_redis():
    """
    Execute the JOIN query across the 5 star-schema tables, reconstruct the
    full feature DataFrame, verify row count, and push to Redis via PyArrow.
    """
    import pandas as pd
    from sqlalchemy import text

    query = """
        SELECT
            d.Driver                 AS Driver,
            r.race_name              AS Race,
            c.compound_name          AS Compound,
            s.year                   AS Year,
            f.lap_number             AS LapNumber,
            f.stint                  AS Stint,
            f.tyre_life              AS TyreLife,
            f.position               AS Position,
            f.lap_time_s             AS `LapTime (s)`,
            f.lap_time_delta         AS LapTime_Delta,
            f.cumulative_degradation AS Cumulative_Degradation,
            f.pit_stop               AS PitStop,
            f.pit_next_lap           AS PitNextLap,
            f.race_progress          AS RaceProgress,
            f.normalized_tyre_life   AS Normalized_TyreLife,
            f.position_change        AS Position_Change
        FROM      fact_lap     f
        JOIN      dim_driver   d  ON f.driver_id   = d.driver_id
        JOIN      dim_race     r  ON f.race_id     = r.race_id
        LEFT JOIN dim_compound c  ON f.compound_id = c.compound_id
        JOIN      dim_season   s  ON f.season_id   = s.season_id
    """

    engine = get_engine()
    log.info("Executing star-schema JOIN query ...")

    with engine.connect() as conn:
        result = conn.execute(text(query))
        rows = result.fetchall()

    df = pd.DataFrame(rows, columns=result.keys())

    log.info(
        "Loaded %d rows and %d columns.",
        len(df),
        len(df.columns)
    )

    expected_rows = 101_371
    if len(df) != expected_rows:
        log.warning(
            "Row count mismatch: expected %d, got %d. "
            "Check for JOIN issues or data changes.",
            expected_rows, len(df)
        )
    else:
        log.info("Row count verified: %d rows.", len(df))

    expected_cols = {
        "Driver", "LapNumber", "Compound", "Stint", "TyreLife", "Position",
        "LapTime (s)", "Race", "Year", "LapTime_Delta",
        "Cumulative_Degradation", "PitStop", "PitNextLap",
        "RaceProgress", "Normalized_TyreLife", "Position_Change"
    }

    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns after JOIN: {missing}")

    client = get_redis_client()
    save_dataframe(client, KEYS["raw"], df)

    log.info(
        "Stored raw DataFrame in Redis under key: %s",
        KEYS["raw"]
    )

# ── Wire tasks into DAG ───────────────────────────────────────────────────────
t1_start_docker = PythonOperator(
    task_id="start_docker_containers",
    python_callable=start_docker_containers,
    dag=dag,
)

t2_load_csv = PythonOperator(
    task_id="load_csv_to_star_schema",
    python_callable=load_csv_to_star_schema,
    dag=dag,
)

t3_ingest = PythonOperator(
    task_id="ingest_to_redis",
    python_callable=ingest_to_redis,
    dag=dag,
)

t1_start_docker >> t2_load_csv >> t3_ingest
