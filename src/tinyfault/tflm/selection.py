"""Frozen Week 2 validation IDs for D3."""

import gzip
import hashlib
import json
import math

from ..utils.io import canonical_json


SELECTIONS = {
    "M1": ("phase2/cifar10/validation.json", 5000, "f576e47448f7d48c722aa1a064fa1deae6b77df6342a5a680274c3f4785359ed"),
    "M2": ("week1/speech_commands/validation.json.gz", 4445, "55158adee46e2cc95250f350270d5e3b10082525aecf87c290316546db34bd21"),
    "M3": ("phase2/toycar/validation.json", 1231, "96cce62c9cde56c79c226ef25f56d06c46c8130bc509b66a4757400dce2dc827"),
    "M4": ("phase2/uci_har/validation.json", 1453, "26cbb36d4f45a47850925eba27bef750eeef5fcfbd760421b09e500b3e1a1fbd"),
    "M5": ("phase2/mitbih/validation.json", 9709, "4d9435492e3a2eafb761f010345a0403601d528118537ff32059380fcd90568d"),
}


def select_ids(model, ids):
    if not isinstance(ids, list) or not all(isinstance(id_, str) for id_ in ids):
        raise ValueError("D3 requires a validation list of exact UTF-8 strings")
    if len(ids) < 1000 or len(set(ids)) != len(ids):
        raise ValueError("D3 requires at least 1,000 distinct validation IDs")
    prefix = f"tinyfault:week2:d3:{model.lower()}:20261121\0".encode("utf-8")

    def sort_key(id_):
        raw = id_.encode("utf-8")
        return hashlib.sha256(prefix + raw).digest(), raw

    return sorted(ids, key=sort_key)[:1000]


def frozen_selection(repo, model):
    filename, pool_size, expected = SELECTIONS[model]
    path = repo / "manifests" / filename
    raw = path.read_bytes()
    ids = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    selected = select_ids(model, ids)
    digest = hashlib.sha256(canonical_json(selected).encode("utf-8")).hexdigest()
    if len(ids) != pool_size or digest != expected:
        raise ValueError(f"{model} frozen validation selection differs from Phase 0")
    return ids, selected, digest


def median_validation_row(rows):
    if (len(rows) != 5 or {row["seed"] for row in rows} != set(range(5))
            or any(row["status"] != "complete" or row["is_synthetic"]
                   or not isinstance(row["validation_metric"], (int, float))
                   or not math.isfinite(row["validation_metric"]) for row in rows)):
        raise ValueError("Median parity requires five completed real Q1 validation rows")
    if len({(row["environment_id"], row["source_sha256"]) for row in rows}) != 1:
        raise ValueError("Median parity requires one Q1 cohort environment and source")
    return sorted(rows, key=lambda row: (row["validation_metric"], row["seed"]))[2]
