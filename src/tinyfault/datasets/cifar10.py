"""Official CIFAR-10 Python batches with the frozen per-class SHA split."""
from collections import Counter
import pickle

import numpy as np

from ..utils.seeds import ordered_split_ids
from .common import ArrayDataset, channel_statistics, file_hash, finish, inventory


# Official checksums also distributed in torchvision.datasets.CIFAR10.
MD5 = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
    "batches.meta": "5ff9c542aee3614f3951f8cda6e48888",
}


def cifar_split(y):
    train, validation = [], []
    for label in range(10):
        ids = np.flatnonzero(y == label).tolist()
        if len(ids) != 5000:
            raise ValueError("CIFAR official training class must contain 5000 images")
        ordered = ordered_split_ids("cifar10-val", ids)
        validation.extend(ordered[:500])
        train.extend(ordered[500:])
    return sorted(train), sorted(validation)


def build(config, root, manifest_root, processed_root):
    root = root / "cifar-10-batches-py"
    for name, expected in MD5.items():
        if file_hash(root / name, "md5") != expected:
            raise ValueError(f"Official CIFAR checksum mismatch: {name}")
    def batch(name):
        # Decode only after official digest validation (pickle is not safe for arbitrary input).
        with (root / name).open("rb") as stream:
            obj = pickle.load(stream, encoding="bytes")
        x = obj[b"data"]
        y = np.asarray(obj[b"labels"], dtype=np.int64)
        if x.dtype != np.uint8 or x.shape != (10000, 3072) or y.shape != (10000,):
            raise ValueError(f"Invalid CIFAR batch: {name}")
        return x.reshape(-1, 3, 32, 32), y
    batches = [batch(f"data_batch_{i}") for i in range(1, 6)] + [batch("test_batch")]
    x = np.concatenate([a for a, _ in batches])
    y = np.concatenate([b for _, b in batches])
    train, val = cifar_split(y[:50000])
    indices = {"train": train, "validation": val, "test": list(range(50000, 60000))}
    # Statistics in scaled pixel space, no augmentation.
    stats = channel_statistics(x, train)
    stats["mean"] = (np.array(stats["mean"]) / 255).tolist()
    stats["std"] = (np.array(stats["std"]) / 255).tolist()
    datasets = {s: ArrayDataset(x, y, ix, stats, augment=s == "train") for s, ix in indices.items()}
    splits = {s: [f"train/{i}" if i < 50000 else f"test/{i-50000}" for i in ix]
              for s, ix in indices.items()}
    # Report official content duplicates without deleting or changing protocol.
    contents = {}
    import hashlib
    for split, ix in indices.items():
        contents[split] = Counter(hashlib.sha256(x[i].tobytes()).hexdigest() for i in ix)
    duplicates = {f"{a}/{b}": len(contents[a].keys() & contents[b].keys())
                  for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    return finish(config, datasets, splits, inventory(root, [root / n for n in MD5]),
                  {"normalization": stats, "official_md5": "PASS", "cross_split_content_duplicates": duplicates,
                   "within_split_duplicate_excess": {s: sum(c.values())-len(c) for s,c in contents.items()},
                   "labels": {s: y[ix].tolist() for s,ix in indices.items()}}, manifest_root)
