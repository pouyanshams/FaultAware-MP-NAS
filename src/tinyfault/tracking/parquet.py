"""A locked, atomic single-file Parquet experiment table; no JSON fallback."""

import json
import math
import re
from pathlib import Path

from filelock import FileLock

from ..utils.io import atomic_write

STRING_FIELDS = (
    "run_id",
    "status",
    "protocol_version",
    "seed_protocol",
    "model_id",
    "dataset_version",
    "metric_name",
    "config_sha256",
    "split_sha256",
    "preprocess_sha256",
    "git_sha",
    "source_sha256",
    "environment_id",
    "gpu_model",
    "device",
    "metadata_json",
)
FIELDS = STRING_FIELDS + (
    "seed",
    "best_epoch",
    "is_synthetic",
    "validation_metric",
    "test_metric",
    "train_seconds",
)
STATUSES = {"running", "paused", "failed", "complete", "diagnostic_complete"}


def arrow_modules():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        return pa, pq
    except ImportError as exc:
        raise RuntimeError(
            "PyArrow is required for actual Parquet tracking. Install requirements/core.txt; no substitute results file was written."
        ) from exc


def validate_record(record):
    if set(record) != set(FIELDS):
        raise ValueError(f"Tracking fields differ: {set(record) ^ set(FIELDS)}")
    if record["status"] not in STATUSES or not record["run_id"]:
        raise ValueError("Invalid run ID or status")
    if record["seed_protocol"] not in ("five", "three"):
        raise ValueError("Invalid seed protocol")
    allowed = range(5) if record["seed_protocol"] == "five" else range(3)
    if type(record["seed"]) is not int or record["seed"] not in allowed:
        raise ValueError("Seed outside selected protocol")
    for key in ("validation_metric", "test_metric"):
        value = record[key]
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"{key} must be finite and in [0,1]")
    if not math.isfinite(record["train_seconds"]) or record["train_seconds"] < 0:
        raise ValueError("Invalid elapsed training time")
    if record["status"] == "complete" and (
        record["validation_metric"] is None or record["test_metric"] is None
    ):
        raise ValueError("Completed runs need both validation and test metrics")
    if record["status"] == "diagnostic_complete" and (
        record["validation_metric"] is None or record["test_metric"] is not None
    ):
        raise ValueError("Completed QAT diagnostics require a validation metric and no test metric")
    metadata = json.loads(record["metadata_json"])
    if metadata.get("identity", {}).get("evaluation_backend") == "d2_integer":
        checksum = metadata.get("best_checkpoint_sha256")
        if record["best_epoch"] is not None and (
            not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None
        ):
            raise ValueError("Integer-selected checkpoints require a SHA-256 receipt")


def _same_metadata(before, after):
    if before == after:
        return True
    old, new = json.loads(before), json.loads(after)
    if new.get("identity", {}).get("evaluation_backend") != "d2_integer":
        return False
    old.pop("best_checkpoint_sha256", None)
    new.pop("best_checkpoint_sha256", None)
    return old == new


class ParquetTracker:
    def __init__(self, path):
        self.path = Path(path)
        self.pa, self.pq = arrow_modules()

    def read(self):
        if not self.path.exists():
            return []
        rows = self.pq.read_table(self.path).to_pylist()
        for row in rows:
            validate_record(row)
        return rows

    def upsert(self, record):
        validate_record(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock", timeout=30):
            rows = self.read()
            existing = next((r for r in rows if r["run_id"] == record["run_id"]), None)
            if existing is not None:
                mutable = {
                    "status",
                    "best_epoch",
                    "validation_metric",
                    "test_metric",
                    "train_seconds",
                    "metadata_json",
                }
                if (any(existing[k] != record[k] for k in set(FIELDS) - mutable)
                        or not _same_metadata(existing["metadata_json"], record["metadata_json"])):
                    raise ValueError("Run identity changed during an upsert")
                if existing["status"] in ("complete", "diagnostic_complete") and existing != record:
                    raise ValueError("A completed result is immutable")
            rows = [r for r in rows if r["run_id"] != record["run_id"]] + [dict(record)]
            schema = self.pa.schema(
                [(name, self.pa.string()) for name in STRING_FIELDS]
                + [
                    ("seed", self.pa.int64()),
                    ("best_epoch", self.pa.int64()),
                    ("is_synthetic", self.pa.bool_()),
                    ("validation_metric", self.pa.float64()),
                    ("test_metric", self.pa.float64()),
                    ("train_seconds", self.pa.float64()),
                ]
            )
            table = self.pa.Table.from_pylist(
                sorted(rows, key=lambda r: r["run_id"]), schema=schema
            )
            atomic_write(
                self.path,
                lambda temp: self.pq.write_table(table, temp, compression="zstd"),
            )
