"""An at-most-once test ledger, including crash ambiguity rather than hidden reruns."""

import json
import math
from pathlib import Path

from ..utils.io import write_json


def evaluate_test_once(path, identity, evaluate):
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["identity"] != identity:
            raise ValueError(
                "Test ledger identity does not match the selected checkpoint"
            )
        if previous["status"] == "complete":
            return previous["metric"]
        raise RuntimeError(
            "A test evaluation was started but not committed. Reconcile this interrupted evaluation explicitly; automatic re-evaluation is prohibited."
        )
    write_json(path, {"identity": identity, "status": "started"})
    metric = float(evaluate())
    if not math.isfinite(metric) or not 0 <= metric <= 1:
        raise ValueError("Test metric must be finite and in [0,1]")
    write_json(path, {"identity": identity, "status": "complete", "metric": metric})
    return metric
