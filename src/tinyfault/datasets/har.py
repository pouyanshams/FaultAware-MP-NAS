"""Original inertial-window HAR, with strictly subject-disjoint splits."""
import numpy as np
import zipfile
import zlib

from ..utils.seeds import ordered_split_ids
from .common import ArrayDataset, channel_statistics, check_disjoint, finish, inventory


CHANNELS = [f"{group}_{axis}" for group in ("body_acc", "body_gyro", "total_acc") for axis in "xyz"]


def part_files(root, part):
    return [root / part / "Inertial Signals" / f"{c}_{part}.txt" for c in CHANNELS] + [
        root / part / f"y_{part}.txt", root / part / f"subject_{part}.txt",
    ]


def read_part(root, part):
    count = {"train": 7352, "test": 2947}[part]
    *paths, yp, sp = part_files(root, part)
    x = np.stack([np.loadtxt(path, dtype=np.float64) for path in paths], axis=1)
    labels = np.loadtxt(yp, dtype=np.int64) - 1
    subjects = np.loadtxt(sp, dtype=np.int64)
    if (x.shape != (count, 9, 128) or labels.shape != (count,)
            or subjects.shape != (count,) or not np.isfinite(x).all()
            or set(labels) != set(range(6))):
        raise ValueError(f"Incomplete/invalid official HAR {part}")
    return x, labels, subjects


def build(config, root, manifest_root, processed_root):
    root = root / "human+activity+recognition+using+smartphones" / "UCI HAR Dataset"
    arrays, labels, subjects, files = {}, {}, {}, []
    for part in ("train", "test"):
        arrays[part], labels[part], subjects[part] = read_part(root, part)
        files.extend(part_files(root, part))
    official = {s: sorted(set(v.tolist())) for s,v in subjects.items()}
    archive = root.parent / 'UCI HAR Dataset.zip'
    archive_verified = False
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            for path in files:
                entry = z.getinfo('UCI HAR Dataset/' + path.relative_to(root).as_posix())
                if zlib.crc32(path.read_bytes()) != entry.CRC:
                    raise ValueError(f'HAR archive CRC mismatch: {path}')
        archive_verified = True
    check_disjoint(official)
    if [len(official[s]) for s in ("train", "test")] != [21, 9]:
        raise ValueError("HAR official subject counts differ")
    val_subjects = sorted(ordered_split_ids("har-val-subject", official["train"])[:4])
    groups = {"train": sorted(set(official["train"]) - set(val_subjects)),
              "validation": val_subjects, "test": official["test"]}
    check_disjoint(groups)
    x = np.concatenate([arrays["train"], arrays["test"]])
    y = np.concatenate([labels["train"], labels["test"]])
    sub = np.concatenate([subjects["train"], subjects["test"]])
    indices = {s: np.flatnonzero(np.isin(sub, g)) for s,g in groups.items()}
    stats = channel_statistics(x, indices["train"])
    # Cast after float64 train-only statistics; final tensors are FP32.
    x = x.astype(np.float32)
    datasets = {s: ArrayDataset(x, y, ix, stats) for s,ix in indices.items()}
    splits = {s: [f"subject/{sub[i]}/" + (f"train/{i}" if i < 7352 else f"test/{i-7352}") for i in ix]
              for s,ix in indices.items()}
    return finish(config, datasets, splits, inventory(root, files),
                  {"subjects": groups, "normalization": stats, "channel_order": CHANNELS,
                   "archive_crc_verified": archive_verified,
                   "labels": {s: y[ix].tolist() for s,ix in indices.items()}}, manifest_root)
