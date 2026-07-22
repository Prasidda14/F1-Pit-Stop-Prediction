"""
dags/dag_03_preprocessing.py
DAG 3 — DATA PREPROCESSING
Applies the exact preprocessing pipeline in the required order.
Stores all split arrays and artifacts in Redis and on disk.
"""

import os
import sys
import pickle
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.redis_utils import (
    get_redis_client, load_dataframe, save_dataframe, save_object, KEYS
)

log = logging.getLogger(__name__)

default_args = {
    "owner": "f1_pipeline",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "email_on_failure": False,
}

dag = DAG(
    dag_id="dag_03_preprocessing",
    default_args=default_args,
    description="Preprocess F1 data: clean → encode → split → scale",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["f1", "preprocessing"],
)

# Columns to scale with RobustScaler
SCALE_COLS = [
    "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)",
    "LapTime_Delta", "Cumulative_Degradation", "RaceProgress",
    "Normalized_TyreLife", "Position_Change",
]

# Final feature order fed to models
FEATURE_COLS = [
    "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)", "LapTime_Delta",
    "Cumulative_Degradation", "RaceProgress", "Normalized_TyreLife", "Position_Change",
    "SC_Flag", "Compound_Ordinal", "Driver_TargetEnc", "Race_TargetEnc",
]


def preprocess():
    """
    Full preprocessing pipeline — order is critical.
    Steps: load → text clean → drop pre-season → SC_Flag + clip →
           compound fill → ordinal encode → train/test split →
           target encode → robust scale → save splits + artifacts
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import RobustScaler

    client = get_redis_client()

    # ── Step 1: Load raw DataFrame from Redis ─────────────────────────────────
    df = load_dataframe(client, KEYS["raw"])
    log.info("Loaded raw DataFrame: %d rows, %d cols", len(df), len(df.columns))

    # ── Step 2: Categorical text cleaning ─────────────────────────────────────
    for col in ["Driver", "Race", "Compound"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.lower()
                .str.strip()
                .str.replace(r"[\s\-]+", "_", regex=True)
            )
    df["Compound"] = df["Compound"].replace("nan", pd.NA)
    log.info("Text cleaning done.")

    # ── Step 3: Drop Pre-Season rows ──────────────────────────────────────────
    pre_season_mask = df["Race"].str.contains("pre_season", case=False, na=False)
    n_drop = pre_season_mask.sum()
    df = df[~pre_season_mask].reset_index(drop=True)
    log.info(f"Dropped {int(n_drop)} Pre-Season rows. Remaining: {len(df)}")

    # ── Step 4: SC_Flag creation + outlier clipping ───────────────────────────
    p95_laptime = df["LapTime (s)"].quantile(0.95)
    df["SC_Flag"] = (
        (df["LapTime (s)"] > p95_laptime) |
        (df["LapTime_Delta"].abs() > 30)
    ).astype(int)
    log.info(f"SC_Flag created. Safety-car laps flagged: {int(df['SC_Flag'].sum())}")

    df["LapTime (s)"]            = df["LapTime (s)"].clip(upper=130)
    df["LapTime_Delta"]          = df["LapTime_Delta"].clip(lower=-30, upper=30)
    df["Cumulative_Degradation"] = df["Cumulative_Degradation"].clip(lower=-150, upper=150)
    log.info("Outlier clipping applied.")

    # ── Step 5: Compound null fill ────────────────────────────────────────────
    df["Compound"] = (
        df.groupby(
            ["Driver", "Race", "Year", "Stint"]
        )["Compound"]
        .transform(
            lambda x: (
                x.fillna(x.mode().iloc[0])
                if x.notna().any() and not x.mode().empty
                else x.fillna("hard")
            )
        )
    )
    null_remaining = df["Compound"].isna().sum()
    log.info(f"Compound nulls after group fill: {int(null_remaining)}")

    # ── Step 6: OrdinalEncoder on Compound ───────────────────────────────────
    compound_order = ["wet", "intermediate", "hard", "medium", "soft"]
    df["Compound"] = df["Compound"].str.lower().str.strip()
    df["Compound"] = df["Compound"].apply(
        lambda x: x if x in compound_order else "hard"
    )
    encoder = OrdinalEncoder(
        categories=[compound_order],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    df["Compound_Ordinal"] = encoder.fit_transform(df[["Compound"]]).astype(float)
    df.drop(columns=["Compound"], inplace=True)
    log.info("OrdinalEncoder applied. Compound_Ordinal range: %.0f–%.0f",
             df["Compound_Ordinal"].min(), df["Compound_Ordinal"].max())

    # ── Step 7: Train/Test split BEFORE target encoding ───────────────────────
    y = df["PitStop"].copy()
    split_df = df.copy()

    train_idx, test_idx = train_test_split(
        split_df.index,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    train_df = split_df.loc[train_idx].copy()
    test_df  = split_df.loc[test_idx].copy()

    y_train = train_df["PitStop"].copy()
    y_test  = test_df["PitStop"].copy()

    log.info(f"Split completed. Train rows: {len(train_df)}, Test rows: {len(test_df)}")

    # ── Step 8: Target Encoding ───────────────────────────────────────────────
    global_mean = float(y_train.mean())

    driver_te_map = (
        train_df.groupby("Driver")["PitStop"]
        .mean()
        .to_dict()
    )
    race_te_map = (
        train_df.groupby("Race")["PitStop"]
        .mean()
        .to_dict()
    )

    train_df["Driver_TargetEnc"] = train_df["Driver"].map(driver_te_map).fillna(global_mean)
    test_df["Driver_TargetEnc"]  = test_df["Driver"].map(driver_te_map).fillna(global_mean)

    train_df["Race_TargetEnc"] = train_df["Race"].map(race_te_map).fillna(global_mean)
    test_df["Race_TargetEnc"]  = test_df["Race"].map(race_te_map).fillna(global_mean)

    log.info(
        f"Target encoding applied. "
        f"Driver map size: {len(driver_te_map)}, "
        f"Race map size: {len(race_te_map)}"
    )

    # ── Step 9: Build final feature matrices ──────────────────────────────────
    X_train = train_df[FEATURE_COLS].copy()
    X_test  = test_df[FEATURE_COLS].copy()

    log.info(f"Feature matrices created. X_train={X_train.shape}, X_test={X_test.shape}")

    # ── Step 10: RobustScaler ─────────────────────────────────────────────────
    scaler = RobustScaler()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS]  = scaler.transform(X_test[SCALE_COLS])
    log.info("RobustScaler applied.")

    # ── Persist splits to Redis ────────────────────────────────────────────────
    save_dataframe(client, KEYS["X_train"], X_train)
    save_dataframe(client, KEYS["X_test"],  X_test)
    save_dataframe(client, KEYS["y_train"], y_train.to_frame())
    save_dataframe(client, KEYS["y_test"],  y_test.to_frame())
    log.info("Splits saved to Redis.")

    # ── Persist artifacts to Redis ─────────────────────────────────────────────
    save_object(client, KEYS["scaler"],      scaler)
    save_object(client, KEYS["encoder"],     encoder)
    save_object(client, KEYS["driver_map"],  driver_te_map)
    save_object(client, KEYS["race_map"],    race_te_map)
    save_object(client, KEYS["driver_mean"], global_mean)
    save_object(client, KEYS["race_mean"],   global_mean)
    log.info("Artifacts saved to Redis.")

    # ── Persist artifacts to disk ──────────────────────────────────────────────
    artifacts_dir = os.getenv("ARTIFACTS_DIR", "/home/prasidda/f1_pitstop_pipeline/models")
    os.makedirs(artifacts_dir, exist_ok=True)

    artifact_files = {
        "scaler.pkl":            scaler,
        "ordinal_encoder.pkl":   encoder,
        "driver_target_enc.pkl": driver_te_map,
        "race_target_enc.pkl":   race_te_map,
        "global_means.pkl":      {
            "driver_global_mean": global_mean,
            "race_global_mean":   global_mean,
        },
    }
    for fname, obj in artifact_files.items():
        fpath = os.path.join(artifacts_dir, fname)
        with open(fpath, "wb") as f:
            pickle.dump(obj, f)
        log.info("Saved artifact: %s", fpath)

    log.info("Preprocessing complete.")


t1_preprocess = PythonOperator(
    task_id="preprocess_data",
    python_callable=preprocess,
    dag=dag,
)
