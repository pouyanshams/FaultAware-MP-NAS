"""An at-most-once test ledger, including crash ambiguity rather than hidden reruns."""

import json
import math
from pathlib import Path

from filelock import FileLock

from ..utils.io import fsync_directory, write_json


def read_test_ledger(path, identity):
    previous = json.loads(Path(path).read_text())
    if previous["identity"] != identity:
        raise ValueError("Test ledger identity does not match the selected checkpoint")
    if previous["status"] != "complete":
        raise RuntimeError(
            "A test evaluation was started but not committed. Reconcile this interrupted evaluation explicitly; automatic re-evaluation is prohibited."
        )
    metric = previous["metric"]
    if type(metric) not in (float, int) or not math.isfinite(metric) or not 0 <= metric <= 1:
        raise ValueError("Committed test metric must be finite and in [0,1]")
    return metric


def evaluate_test_once(path, identity, evaluate, *, reuse_completed=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        if path.exists():
            metric = read_test_ledger(path, identity)
            if not reuse_completed:
                raise RuntimeError("Duplicate test evaluation is prohibited; the ledger is complete")
            return metric
        write_json(path, {"identity": identity, "status": "started"})
        fsync_directory(path.parent)
        metric = float(evaluate())
        if not math.isfinite(metric) or not 0 <= metric <= 1:
            raise ValueError("Test metric must be finite and in [0,1]")
        write_json(path, {"identity": identity, "status": "complete", "metric": metric})
        fsync_directory(path.parent)
        return metric
