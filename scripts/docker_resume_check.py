"""Assert actual persisted Parquet/checkpoint state; synthetic Phase 1 only."""

import argparse
import json
from pathlib import Path
import unittest
import sys

from _bootstrap import ROOT
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.tracking.parquet import ParquetTracker
from tinyfault.evaluation.aggregate import aggregate_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("paused", "complete"))
    parser.add_argument("--output-root", type=Path, default=Path("/output"))
    args = parser.parse_args()
    root = args.output_root
    resumed_root = root / "resumed"
    checkpoints = list((resumed_root / "checkpoints").glob("*/last.pt"))
    assert len(checkpoints) == 1, checkpoints
    checkpoint = load_checkpoint(checkpoints[0])
    table = resumed_root / "results/experiments.parquet"
    assert table.read_bytes()[:4] == b"PAR1"
    rows = ParquetTracker(table).read()
    assert len(rows) == 1 and rows[0]["is_synthetic"]
    assert rows[0]["status"] == checkpoint["state"]["status"]
    assert checkpoint["git_sha"], "Host-supplied Git provenance must be present in the CPU image"
    if args.stage == "paused":
        assert checkpoint["state"]["status"] == "paused"
        assert checkpoint["state"]["global_step"] == 1
        assert checkpoint["sampler"]["cursor"] == 1
        assert checkpoint["state"]["epoch"] == 0
        # Fixed in-container path survives removal of the first container.
        (root / "resume-path.txt").write_text(str(checkpoints[0]))
    else:
        assert checkpoint["state"]["status"] == "complete"
        baseline_paths = list((root / "baseline/checkpoints").glob("*/last.pt"))
        assert len(baseline_paths) == 1
        baseline = load_checkpoint(baseline_paths[0])
        sys.path.insert(0, str(ROOT / "tests"))
        from common import assert_nested_equal

        case = unittest.TestCase()
        for key in ("model", "optimizer", "scheduler", "sampler"):
            assert_nested_equal(case, baseline[key], checkpoint[key])
        for key in ("global_step", "best_metric", "test_metric"):
            assert baseline["state"][key] == checkpoint["state"][key]
        assert aggregate_records(rows) == []
    print(json.dumps({"stage": args.stage, "passed": True,
                      "checkpoint": str(checkpoints[0]), "git_sha": checkpoint["git_sha"],
                      "status": rows[0]["status"], "is_synthetic": True}, indent=2))


if __name__ == "__main__":
    main()
