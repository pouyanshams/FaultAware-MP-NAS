"""Acknowledge batches after optimizer updates, never when prefetched."""

import hashlib
from itertools import islice

import torch
from torch.utils.data import Sampler


class ResumableBatchSampler(Sampler):
    def __init__(self, size, batch_size, seed):
        if size < 2 or batch_size < 2:
            raise ValueError("At least two samples and batch_size>=2 are required")
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.epoch = self.cursor = 0
        full_batches, remainder = divmod(size, batch_size)
        self.batch_count = full_batches + (remainder > 1)
        self._epoch_batches = None

    def batches(self):
        return [batch.copy() for batch in self._batches()]

    def _batches(self):
        if self._epoch_batches is not None:
            return self._epoch_batches
        seed = int.from_bytes(
            hashlib.sha256(f"{self.seed}|batch-order|{self.epoch}".encode()).digest()[
                :8
            ],
            "big",
        ) % (2**63 - 1)
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(self.size, generator=generator).tolist()
        batches = [
            indices[i : i + self.batch_size]
            for i in range(0, self.size, self.batch_size)
        ]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        self._epoch_batches = batches
        return batches

    def __iter__(self):
        for batch in islice(self._batches(), self.cursor, None):
            yield batch.copy()

    def __len__(self):
        return self.batch_count - self.cursor

    def commit(self):
        if self.cursor >= self.batch_count:
            raise RuntimeError("Cannot acknowledge beyond the end of the epoch")
        self.cursor += 1

    def next_epoch(self):
        if self.cursor != self.batch_count:
            raise RuntimeError("Cannot advance an unfinished epoch")
        self.epoch += 1
        self.cursor = 0
        self._epoch_batches = None

    def state_dict(self):
        return {
            k: getattr(self, k)
            for k in ("size", "batch_size", "seed", "epoch", "cursor")
        }

    def load_state_dict(self, state):
        if any(state[k] != getattr(self, k) for k in ("size", "batch_size", "seed")):
            raise ValueError("Sampler dataset, batch size, or training seed changed")
        if state["epoch"] < 0 or state["cursor"] < 0:
            raise ValueError("Invalid sampler position")
        if state["cursor"] > self.batch_count:
            raise ValueError("Sampler position is outside the epoch")
        if state["epoch"] != self.epoch:
            self._epoch_batches = None
        self.epoch, self.cursor = state["epoch"], state["cursor"]
