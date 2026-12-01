"""Trusted local checkpoints; torch.load uses pickle for Python/NumPy RNG state."""

import copy
import time

import torch

from ..utils.io import atomic_write

CHECKPOINT_VERSION = 1


def save_checkpoint(path, payload):
    value = copy.deepcopy(payload)
    value["checkpoint_version"] = CHECKPOINT_VERSION
    atomic_write(path, lambda temp: torch.save(value, temp))


def load_checkpoint(path):
    # Never load an untrusted/downloaded checkpoint through this infrastructure.
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint schema")
    return value


class CheckpointTimer:
    def __init__(self, seconds=600, clock=time.monotonic):
        if seconds <= 0:
            raise ValueError("Checkpoint interval must be positive")
        self.seconds, self.clock = seconds, clock
        self.last = clock()

    def due(self):
        return self.clock() - self.last >= self.seconds

    def reset(self):
        self.last = self.clock()
