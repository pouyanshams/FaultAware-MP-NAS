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


def integer_smoke_components(config, seed):
    """Exercise the production lifecycle on small synthetic image and label slices."""
    from ..datasets.common import DatasetBundle, fingerprint
    from ..qat.model import QATModel
    from .qat_evaluation import attach_integer_evaluation

    seed_everything(seed)
    batch_size = config["training"]["batch_size"]
    classes = config["model"]["output_features"]
    generator = torch.Generator().manual_seed(972)
    n = batch_size + 1
    x = torch.randn(n + 8, *config["dataset"]["input_shape"], generator=generator)
    y = (x[:, 0].mean(dim=(1, 2)) > 0).long()
    network = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, kernel_size=1), torch.nn.ReLU(), torch.nn.Dropout(0.25),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        torch.nn.Linear(4, classes),
    )
    model = QATModel(network, **config["qat"])
    datasets = {"train": TensorDataset(x[:n], y[:n]), "validation": TensorDataset(x[n:n + 4], y[n:n + 4]),
                "test": TensorDataset(x[n + 4:], y[n + 4:])}
    splits = {name: [f"synthetic/{name}/{i}" for i in range(len(ds))] for name, ds in datasets.items()}
    split_sha256 = fingerprint(splits)
    preprocess_sha256 = hashlib.sha256(b"synthetic-d2-qat-fixture-v1").hexdigest()
    bundle = DatasetBundle(datasets, {"splits": splits, "split_sha256": split_sha256,
                                     "preprocess_sha256": preprocess_sha256})

    def fake_quant_forbidden(*args):
        raise AssertionError("Production lifecycle must use D2")

    components = Components(model, datasets["train"], fake_quant_forbidden, split_sha256, preprocess_sha256)
    return attach_integer_evaluation(components, config, bundle)
