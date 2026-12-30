"""
utils/db_utils.py
Provides SQLAlchemy engine and raw PyMySQL connection to MariaDB.
"""

import os
from urllib.parse import quote
import pymysql
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()


def get_engine():
    """
    Return SQLAlchemy engine for MariaDB.
    """
    user = os.getenv("MARIADB_USER", "student")
    password = os.environ['MARIADB_PASSWORD']
    host = os.getenv("MARIADB_HOST", "127.0.0.1")
    port = int(os.getenv("MARIADB_PORT", 3306))
    database = os.getenv("MARIADB_DATABASE", "F1_PitStop")

    url = (
        f"mysql+pymysql://{user}:{quote(password, safe='')}"
        f"@{host}:{port}/{database}?charset=utf8mb4"
    )

    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=3600,
        future=True,
    )


def get_connection():
    """
    Return raw PyMySQL connection.
    """
    return pymysql.connect(
        host=os.getenv("MARIADB_HOST", "127.0.0.1"),
        port=int(os.getenv("MARIADB_PORT", 3306)),
        user=os.getenv("MARIADB_USER", "student"),
        password=os.environ['MARIADB_PASSWORD'],
        database=os.getenv("MARIADB_DATABASE", "F1_PitStop"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )


def ensure_monitoring_tables():
    """
    Create monitoring tables if they do not already exist.
    """

    engine = get_engine()

    with engine.begin() as conn:

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS pipeline_validation_log (
                id INT AUTO_INCREMENT PRIMARY KEY,
                run_timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                check_name VARCHAR(120) NOT NULL,
                status VARCHAR(20) NOT NULL,
                detail TEXT,
                row_count INT
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS prediction_log (
                id INT AUTO_INCREMENT PRIMARY KEY,
                request_timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                LapNumber FLOAT,
                Stint FLOAT,
                TyreLife FLOAT,
                Position FLOAT,
                LapTime_s FLOAT,
                LapTime_Delta FLOAT,
                Cumulative_Degradation FLOAT,
                RaceProgress FLOAT,
                Normalized_TyreLife FLOAT,
                Position_Change FLOAT,
                SC_Flag FLOAT,
                Compound_Ordinal FLOAT,
                Driver_TargetEnc FLOAT,
                Race_TargetEnc FLOAT,
                pit_probability FLOAT,
                pit_prediction INT,
                model_version VARCHAR(80)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS model_metrics_log (
                id INT AUTO_INCREMENT PRIMARY KEY,
                run_timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                model_name VARCHAR(80) NOT NULL,
                roc_auc FLOAT,
                accuracy FLOAT,
                precision_pit FLOAT,
                recall_pit FLOAT,
                f1_pit FLOAT,
                run_id VARCHAR(64)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """))
