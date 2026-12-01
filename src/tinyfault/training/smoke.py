"""Tiny synthetic fixture only; this is not any of the five reference models."""

import hashlib

import torch
from torch.utils.data import TensorDataset

from ..utils.seeds import seed_everything
from .engine import Components


def synthetic_components(seed):
    seed_everything(seed)
    generator = torch.Generator().manual_seed(971)
    x = torch.randn(259, 4, generator=generator, dtype=torch.float32)
    y = (x[:, 0] + x[:, 1] > 0).long()
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.25),
        torch.nn.Linear(8, 2),
    )

    def evaluate(network, split):
        # Distinct fixed synthetic evaluation slices; no benchmark numbers.
        start, end = (240, 249) if split == "validation" else (249, 259)
        device = next(network.parameters()).device
        return (
            (network(x[start:end].to(device)).argmax(1) == y[start:end].to(device))
            .float()
            .mean()
            .item()
        )

    checksum = hashlib.sha256(b"synthetic-phase1-fixture-v1").hexdigest()
    return Components(
        model, TensorDataset(x[:240], y[:240]), evaluate, checksum, checksum
    )
