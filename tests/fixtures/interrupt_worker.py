"""Synthetic subprocess fixture used only by the SIGTERM integration test."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, MemoryTracker, config, synthetic_components
import torch
from tinyfault.training.engine import TrainingSession


class SlowFixture(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        if self.training:
            time.sleep(0.03)
        return self.net(x)


if __name__ == "__main__":
    torch.set_num_threads(1)
    value = synthetic_components(0)
    value.model = SlowFixture(value.model)
    session = TrainingSession(
        config(),
        value,
        repo_root=ROOT,
        output_root=sys.argv[1],
        seed=0,
        device="cpu",
        tracker=MemoryTracker(),
        is_synthetic=True,
        smoke_epochs=200,
    )
    result = session.run()
    print(result["status"])
