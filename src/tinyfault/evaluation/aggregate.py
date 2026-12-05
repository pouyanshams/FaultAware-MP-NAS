"""Aggregate complete, comparable cohorts; never pool three/five-seed protocols."""

import math
import json
import statistics
from collections import defaultdict

from ..config import SEED_PROTOCOLS
from ..tracking.parquet import validate_record

GROUP_FIELDS = (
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
    "device",
)


def aggregate_records(records):
    groups = defaultdict(list)
    for record in records:
        validate_record(record)
        if record["is_synthetic"] or record["status"] != "complete":
            continue
        if json.loads(record['metadata_json']).get('identity', {}).get('diagnostic', False):
            continue
        groups[tuple(record[k] for k in GROUP_FIELDS)].append(record)
    results = []
    for identity, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        meta = dict(zip(GROUP_FIELDS, identity))
        expected = SEED_PROTOCOLS[meta["seed_protocol"]]
        seeds = [r["seed"] for r in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError(
                f"Duplicate seeds for {meta['model_id']}; select an explicit cohort, never the best run"
            )
        if set(seeds) != set(expected):
            raise ValueError(
                f"Incomplete {meta['model_id']} {meta['seed_protocol']}-seed cohort: expected {expected}, got {sorted(seeds)}"
            )
        row = {**meta, "n": len(rows), "ddof": 1}
        for split in ("validation", "test"):
            values = [r[f"{split}_metric"] for r in rows]
            row[f"{split}_mean"] = statistics.mean(values)
            row[f"{split}_sample_variance"] = statistics.variance(values)
            row[f"{split}_sample_std"] = math.sqrt(row[f"{split}_sample_variance"])
        row["validation_seed_std_below_0_01"] = row["validation_sample_std"] < 0.01
        results.append(row)
    return results
