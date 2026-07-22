"""
utils/redis_utils.py
Handles Redis I/O for the F1 pipeline.
"""

import pickle
import os

import pyarrow as pa
import pyarrow.ipc as ipc
import redis
from dotenv import load_dotenv

load_dotenv()


def get_redis_client() -> redis.Redis:
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "127.0.0.1"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        db=int(os.getenv("REDIS_DB", 0)),
        decode_responses=False,
    )


def save_dataframe(client: redis.Redis, key: str, df) -> None:
    table = pa.Table.from_pandas(df, preserve_index=True)

    sink = pa.BufferOutputStream()

    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)

    client.set(key, sink.getvalue().to_pybytes())


def load_dataframe(client: redis.Redis, key: str):
    raw = client.get(key)

    if raw is None:
        raise KeyError(f"Redis key not found: {key}")

    buffer = pa.py_buffer(raw)

    reader = ipc.open_stream(buffer)

    return reader.read_pandas()


def save_object(client: redis.Redis, key: str, obj):
    client.set(key, pickle.dumps(obj))


def load_object(client: redis.Redis, key: str):
    raw = client.get(key)

    if raw is None:
        raise KeyError(f"Redis key not found: {key}")

    return pickle.loads(raw)


KEYS = {
    "raw": "f1:raw:dataframe",
    "X_train": "f1:splits:X_train",
    "X_test": "f1:splits:X_test",
    "y_train": "f1:splits:y_train",
    "y_test": "f1:splits:y_test",
    "model_xgb": "f1:model:xgb",
    "model_lr": "f1:model:lr",
    "scaler": "f1:artifacts:scaler",
    "encoder": "f1:artifacts:encoder",
    "driver_map": "f1:artifacts:driver_map",
    "race_map": "f1:artifacts:race_map",
    "driver_mean": "f1:artifacts:driver_global_mean",
    "race_mean": "f1:artifacts:race_global_mean",
}
