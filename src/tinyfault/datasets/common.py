"""Small dataset bundle API; raw files are read-only and never downloaded."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.io import canonical_json, write_json


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_hash(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(root, paths):
    return [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
             "sha256": file_hash(p)} for p in sorted(set(paths))]


def check_disjoint(groups):
    keys = list(groups)
    for i, a in enumerate(keys):
        if len(set(groups[a])) != len(groups[a]):
            raise ValueError(f"Duplicate IDs within {a}")
        for b in keys[i + 1:]:
            if set(groups[a]) & set(groups[b]):
                raise ValueError(f"Split leakage: {a}/{b}")


def channel_statistics(x, indices):
    # Accumulate in float64, in bounded chunks; fit on train only, ddof=0.
    count = 0
    total = np.zeros(x.shape[1], dtype=np.float64)
    squares = total.copy()
    for start in range(0, len(indices), 256):
        chunk = np.asarray(x[indices[start:start + 256]], dtype=np.float64)
        axes = (0,) + tuple(range(2, chunk.ndim))
        total += chunk.sum(axis=axes)
        squares += np.square(chunk).sum(axis=axes)
        count += chunk.shape[0] * int(np.prod(chunk.shape[2:]))
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    return {"mean": mean.tolist(), "std": std.tolist(), "ddof": 0,
            "fit_split": "train", "positions_per_channel": count, "eps": 1e-8}


class ArrayDataset(Dataset):
    def __init__(self, x, y, indices, stats=None, augment=False):
        self.x, self.y = x, y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats, self.augment = stats, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        x = torch.from_numpy(np.array(self.x[i], dtype=np.float32, copy=True))
        if self.x.dtype == np.uint8:
            x.div_(255)
        if self.augment:
            x = torch.nn.functional.pad(x, (4, 4, 4, 4), value=0)
            top, left = torch.randint(0, 9, (2,)).tolist()
            x = x[:, top:top + 32, left:left + 32]
            if torch.rand(()).item() < 0.5:
                x = x.flip(-1)
        if self.stats:
            shape = (-1,) + (1,) * (x.ndim - 1)
            mean = torch.tensor(self.stats["mean"], dtype=torch.float32).reshape(shape)
            std = torch.tensor(self.stats["std"], dtype=torch.float32).clamp_min(1e-8).reshape(shape)
            x = (x - mean) / std
        return x.contiguous(), torch.tensor(int(self.y[i]), dtype=torch.long)


@dataclass
class DatasetBundle:
    datasets: dict
    manifest: dict

    @property
    def train(self):
        return self.datasets["train"]

    @property
    def validation(self):
        return self.datasets["validation"]

    @property
    def test(self):
        return self.datasets["test"]

    @property
    def split_sha256(self):
        return self.manifest["split_sha256"]

    @property
    def preprocess_sha256(self):
        return self.manifest["preprocess_sha256"]

    @property
    def class_counts(self):
        return self.manifest["class_counts"]["train"]


def write_dataset_manifest(value, manifest_root):
    dest = Path(manifest_root) / value["dataset"]
    for split, ids in value["splits"].items():
        write_json(dest / f"{split}.json", ids)
    write_json(dest / "manifest.json", value)


def finish(config, datasets, splits, raw_inventory, details, manifest_root):
    check_disjoint(splits)
    value = {"dataset": config["dataset"]["name"], "version": config["dataset"]["version"],
             "split_seed": 20261121, "splits": splits, "split_sha256": fingerprint(splits),
             "raw_inventory": raw_inventory, "details": details,
             "class_counts": {s: np.bincount(np.asarray(details["labels"][s], dtype=np.int64),
                                              minlength=len(config["dataset"].get("classes", [0, 1]))).tolist()
                              for s in splits}}
    del details["labels"]
    value["preprocess_sha256"] = fingerprint({"recipe": config["dataset"]["preprocessing"],
                                             "details": details, "raw_inventory": raw_inventory})
    if manifest_root is not None:
        write_dataset_manifest(value, manifest_root)
    return DatasetBundle(datasets, value)
