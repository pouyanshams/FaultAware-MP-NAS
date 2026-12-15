"""Use the frozen D2 representation and scoring inside the training lifecycle."""

import torch

from ..datasets.common import fingerprint
from ..integer import IntegerSimulator
from ..integer.arithmetic import IntegerExecutionError
from ..integer.validation import _class_scores, _clip_scores


def attach_integer_evaluation(components, config, bundle):
    """Add the production evaluator without changing the original D1 callback."""
    components.test_split_sha256 = fingerprint(bundle.manifest["splits"]["test"])

    @torch.no_grad()
    def evaluate(snapshot, split):
        if split not in ("validation", "test"):
            raise ValueError("D2 training evaluation requires validation or test")
        simulator = IntegerSimulator(snapshot, config["dataset"]["input_shape"])
        if simulator.violations:
            raise IntegerExecutionError(**simulator.violations[0])
        dataset = bundle.datasets[split]
        ids = bundle.manifest["splits"][split]
        if not ids or len(ids) != len(dataset) or len(set(ids)) != len(ids):
            raise ValueError(f"D2 requires the complete frozen {split} split")

        def infer(features, sample_ids):
            return simulator.run(simulator.encode_input(features), sample_ids=sample_ids)

        if config["model"]["id"] == "M3":
            scores = _clip_scores(dataset, ids, infer, simulator, baseline=None)
        else:
            scores = _class_scores(config, dataset, ids, infer, baseline=None)
        return scores["integer_metric"]

    components.integer_evaluate = evaluate
    return components
