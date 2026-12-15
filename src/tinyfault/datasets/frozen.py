"""Load the published Week 1 splits independently for production QAT."""

import gzip
import importlib
import json
import os
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .common import ArrayDataset, DatasetBundle, check_disjoint, file_hash, fingerprint


_LOADERS = {
    "cifar10": ("manifests/phase2/cifar10/manifest.json", "cifar10", "_cifar"),
    "speech_commands": ("manifests/week1/speech_commands/manifest.json.gz", "speech_commands", "_speech"),
    "toycar": ("manifests/phase2/toycar/manifest.json", "toycar", "_toycar"),
    "uci_har": ("manifests/phase2/uci_har/manifest.json", "har", "_har"),
    "mitbih": ("manifests/phase2/mitbih/manifest.json", "mitbih", "_mitbih"),
}


class _Splits(dict):
    def __init__(self, materialize):
        super().__init__()
        self.materialize = materialize

    def __missing__(self, split):
        if split not in ("train", "validation", "test"):
            raise KeyError(split)
        dataset = self.materialize(split)
        self[split] = dataset
        return dataset


def _published_manifest(repo, config, relative):
    path = repo / relative
    receipts = dict(
        (name, digest) for digest, name in
        (line.split("  ", 1) for line in (repo / "results/week1/SHA256SUMS.txt").read_text().splitlines())
    )
    if file_hash(path) != receipts[relative]:
        raise ValueError("Published dataset manifest SHA-256 mismatch")
    data = path.read_bytes()
    manifest = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    check_disjoint(manifest["splits"])
    if set(manifest["splits"]) != {"train", "validation", "test"}:
        raise ValueError("Production QAT requires the three frozen splits")
    if (manifest["dataset"] != config["dataset"]["name"]
            or manifest["version"] != config["dataset"]["version"]
            or manifest["split_sha256"] != fingerprint(manifest["splits"])
            or manifest["preprocess_sha256"] != fingerprint({
                "recipe": config["dataset"]["preprocessing"],
                "details": manifest["details"],
                "raw_inventory": manifest["raw_inventory"],
            })):
        raise ValueError("Published dataset fingerprints differ from the frozen recipe")
    return manifest


def build_frozen_bundle(config, *, raw_root=None, processed_root=None):
    """Verify split metadata up front and open raw data only for requested splits."""
    repo = Path(__file__).resolve().parents[3]
    raw_root = raw_root or os.environ.get("TINYFAULT_DATA_ROOT")
    if raw_root is None:
        raise ValueError("Production QAT requires an explicit raw dataset root")
    root = Path(raw_root).expanduser().resolve()
    if root == repo or repo in root.parents:
        raise ValueError("Raw datasets must remain outside the repository")
    if not root.is_dir():
        raise FileNotFoundError(root)
    if processed_root is not None:
        cache = Path(processed_root).resolve()
        if cache == root or root in cache.parents:
            raise ValueError("Generated artifacts must not be written into raw data")
    relative, module, loader = _LOADERS[config["dataset"]["name"]]
    manifest = _published_manifest(repo, config, relative)
    materialize = globals()[loader](importlib.import_module(f"{__package__}.{module}"),
                                    root, config, manifest, processed_root)
    return DatasetBundle(_Splits(materialize), manifest)


def _verify_files(root, manifest):
    hashes = {item["path"]: item.get("sha256") for item in manifest["raw_inventory"]}

    @lru_cache(maxsize=None)
    def verify(name):
        path = root / name
        expected = hashes.get(name)
        if not expected or file_hash(path) != expected:
            raise ValueError(f"Raw dataset file differs from the published receipt: {name}")
        return path

    return verify


def _arrays(manifest, split, x, y, indices, *, stats=None, augment=False):
    expected = manifest["class_counts"][split]
    counts = np.bincount(y[indices], minlength=len(expected)).tolist()
    if len(indices) != len(manifest["splits"][split]) or counts != expected:
        raise ValueError(f"Loaded {split} labels differ from the frozen manifest")
    return ArrayDataset(x, y, indices, stats, augment=augment)


def _cifar(loader, root, config, manifest, cache):
    verify = _verify_files(root / "cifar-10-batches-py", manifest)
    stats = manifest["details"]["normalization"]

    @lru_cache(maxsize=2)
    def read(part):
        names = ("test_batch",) if part == "test" else tuple(f"data_batch_{i}" for i in range(1, 6))
        arrays, labels = zip(*(loader.read_batch(verify(name)) for name in names))
        return np.concatenate(arrays), np.concatenate(labels)

    def materialize(split):
        part = "test" if split == "test" else "train"
        x, y = read(part)
        indices = [int(sample.removeprefix(part + "/")) for sample in manifest["splits"][split]]
        return _arrays(manifest, split, x, y, indices, stats=stats, augment=split == "train")

    return materialize


def _har(loader, root, config, manifest, cache):
    root = root / "human+activity+recognition+using+smartphones" / "UCI HAR Dataset"
    verify = _verify_files(root, manifest)
    stats = manifest["details"]["normalization"]

    @lru_cache(maxsize=2)
    def read(part):
        for path in loader.part_files(root, part):
            verify(path.relative_to(root).as_posix())
        x, y, subjects = loader.read_part(root, part)
        return x.astype(np.float32), y, subjects

    def materialize(split):
        part = "test" if split == "test" else "train"
        x, y, subjects = read(part)
        ids = manifest["splits"][split]
        indices = [int(sample.rsplit("/", 1)[1]) for sample in ids]
        if ids != [f"subject/{subjects[i]}/{part}/{i}" for i in indices]:
            raise ValueError(f"HAR {split} subject IDs differ from the frozen manifest")
        return _arrays(manifest, split, x, y, indices, stats=stats)

    return materialize


def _mitbih(loader, root, config, manifest, cache):
    root = root / "mit-bih-arrhythmia-database-1.0.0"
    verify = _verify_files(root, manifest)
    mapping = loader.label_map(config["dataset"])
    sos = loader.filter_coefficients()

    def materialize(split):
        arrays, labels, ids = [], [], []
        for record in manifest["details"]["records"][split]:
            for ext in ("hea", "dat", "atr"):
                verify(f"{record}.{ext}")
            x, y, record_ids, _ = loader.read_record(root, record, mapping, sos)
            arrays.append(x)
            labels.append(y)
            ids.extend(record_ids)
        if ids != manifest["splits"][split]:
            raise ValueError(f"MIT-BIH {split} beats differ from the frozen manifest")
        return _arrays(manifest, split, np.concatenate(arrays), np.concatenate(labels), np.arange(len(ids)))

    return materialize


def _toycar(loader, root, config, manifest, cache):
    root = root / "ToyCar"
    verify = _verify_files(root, manifest)
    inventory = manifest["raw_inventory"]
    cache_paths = loader.frame_cache_paths(config, cache, inventory)
    counts = manifest["details"]["clip_window_counts"]

    def materialize(split):
        ids = manifest["splits"][split]
        for sample in ids:
            verify(sample)
        labels = [int(sample.split("/")[-1].startswith("anomaly_")) for sample in ids]
        if np.bincount(labels, minlength=2).tolist() != manifest["class_counts"][split]:
            raise ValueError(f"ToyCar {split} classes differ from the frozen manifest")
        return loader.Clips(root, ids, labels, counts, train=split == "train", cache_paths=cache_paths)

    return materialize


def _speech(loader, root, config, manifest, cache):
    dataset = config["dataset"]
    split_config = dataset["split"]
    recipe = dataset["preprocessing"]
    details = manifest["details"]
    packages = details["frontend_packages"]
    if any(version(name) != pinned for name, pinned in packages.items()):
        raise ValueError("Speech Commands frontend versions differ from the frozen manifest")
    root = loader.find_extracted_root(root, [split_config["validation_list"], split_config["test_list"]])
    verify = _verify_files(root, manifest)
    classes = {word: i for i, word in enumerate(dataset["classes"][:-2])}
    mfcc = loader.MFCC(recipe["mfcc"], recipe["sample_rate"], recipe["clip_samples"])

    def materialize(split):
        silence = details["silence"][split]
        noise = {name: loader.read_audio(verify(name), recipe["sample_rate"])
                 for name in details["background_files"][split]}
        samples = []
        for name in manifest["splits"][split]:
            if name in silence:
                label = len(classes) + 1
            else:
                verify(name)
                label = classes.get(name.split("/", 1)[0], len(classes))
            samples.append((name, label))
        if np.bincount([label for _, label in samples], minlength=len(classes) + 2).tolist() != manifest["class_counts"][split]:
            raise ValueError(f"Speech Commands {split} classes differ from the frozen manifest")
        return loader.SpeechCommands(root, samples, split, recipe, mfcc, noise, silence)

    return materialize
