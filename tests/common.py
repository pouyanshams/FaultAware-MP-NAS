"""Synthetic test helpers. These are never benchmark results."""

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from tinyfault.config import load_config
from tinyfault.tracking.parquet import validate_record
from tinyfault.training.smoke import synthetic_components as synthetic_components


def config(name="m1_resnet8.yaml"):
    return load_config(ROOT / "configs" / name)


class MemoryTracker:
    """Test double for engine isolation, never a production Parquet substitute."""

    def __init__(self):
        self.rows = {}

    def upsert(self, row):
        validate_record(row)
        self.rows[row["run_id"]] = copy.deepcopy(row)


def record(seed=0, protocol="five", synthetic=False):
    # Deliberately artificial fixture for statistical/IO assertions only.
    row = {
        key: "fixture"
        for key in (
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
    }
    row.update(
        run_id=f"fixture-{protocol}-{seed}",
        status="complete",
        protocol_version="test-fixture",
        seed_protocol=protocol,
        model_id="M1",
        metric_name="accuracy",
        git_sha=None,
        gpu_model=None,
        metadata_json=json.dumps({"test_fixture": True}),
        seed=seed,
        best_epoch=1,
        is_synthetic=synthetic,
        validation_metric=0.5 + seed * 0.1,
        test_metric=0.4 + seed * 0.1,
        train_seconds=0.0,
    )
    return row


def assert_nested_equal(test, a, b):
    if isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        test.assertEqual(a.keys(), b.keys())
        for key in a:
            assert_nested_equal(test, a[key], b[key])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_nested_equal(test, x, y)
    else:
        test.assertEqual(a, b)
