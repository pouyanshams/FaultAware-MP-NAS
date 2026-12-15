"""DCASE 2020 ToyCar: clip splits first; shared normal-only window training."""
from importlib.metadata import version
import math
from pathlib import Path
import platform
import re
import zipfile
import zlib

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from ..utils.seeds import ordered_split_ids
from ..utils.io import atomic_write
from .common import fingerprint, finish, inventory


def clip_score(reference, reconstruction):
    """One score per original clip, not one score per frame/window."""
    a, b = np.asarray(reference), np.asarray(reconstruction)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 640 or not len(a):
        raise ValueError('Expected matching nonempty [windows,640] arrays')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite reconstruction')
    return float(np.mean((a.astype(np.float64)-b.astype(np.float64))**2))


def machine_auc(machine_ids, labels, scores):
    """Tie-aware ROC-AUC for each ID, then the required unweighted mean."""
    from scipy.stats import rankdata
    machines, y, score = np.asarray(machine_ids), np.asarray(labels), np.asarray(scores)
    if machines.shape != y.shape or y.shape != score.shape or not np.isfinite(score).all():
        raise ValueError('Invalid clip-level score arrays')
    if set(machines) != {'01','02','03','04'} or set(y) != {0,1}:
        raise ValueError('Expected four machine IDs and binary anomaly labels')
    aucs={}
    for m in ('01','02','03','04'):
        truth=y[machines==m]; values=score[machines==m]
        n1=int((truth==1).sum()); n0=int((truth==0).sum())
        if not n1 or not n0:
            raise ValueError(f'Both labels required for machine {m}')
        aucs[m]=float((rankdata(values)[truth==1].sum()-n1*(n1+1)/2)/(n1*n0))
    return {'per_machine_auc':aucs,'mean_machine_auc':float(np.mean(list(aucs.values())))}


def log_mel_frames(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or len(audio) < 2048 or not np.isfinite(audio).all():
        raise ValueError(f"ToyCar requires finite mono 16kHz audio with >=5 frames: {path}")
    mel = librosa.feature.melspectrogram(y=audio, sr=rate, n_fft=1024, hop_length=512,
        win_length=1024, window="hann", center=True, pad_mode="reflect", power=2.0,
        n_mels=128, fmin=0, fmax=8000, htk=False, norm="slaney")
    frames = np.ascontiguousarray((10 * np.log10(mel + 2.220446049250313e-16)).T, dtype=np.float32)
    if len(frames) < 5 or not np.isfinite(frames).all():
        raise ValueError(f"Invalid ToyCar features: {path}")
    return frames


def feature_windows(frames):
    windows = np.lib.stride_tricks.sliding_window_view(frames, 5, axis=0)
    return windows.transpose(0, 2, 1).reshape(-1, 640).copy()


def features(path):
    return feature_windows(log_mel_frames(path))


def load_clip_frames(path, window_count, cache_path):
    shape = (window_count + 4, 128)
    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                frames = archive["frames"]
            if frames.shape == shape and frames.dtype == np.float32 and np.isfinite(frames).all():
                return frames
        except (OSError, ValueError, EOFError, KeyError, TypeError, zipfile.BadZipFile):
            pass  # Recompute an incomplete or unreadable cache entry.
    frames = log_mel_frames(path)
    if frames.shape != shape:
        raise ValueError(f"ToyCar window count differs from inventory: {path}")
    if cache_path is not None:
        def save(temporary):
            with temporary.open("wb") as stream:
                np.savez(stream, frames=frames)

        atomic_write(cache_path, save)
    return frames


class Clips(Dataset):
    def __init__(self, root, ids, labels, frame_counts, train=False, cache_paths=None):
        self.root, self.ids, self.labels, self.train = root, ids, labels, train
        self.machine_ids = [re.search(r'_id_(0[1-4])_',i)[1] for i in ids]
        self.ends = np.cumsum([frame_counts[i] for i in ids])
        self.window_counts = [frame_counts[i] for i in ids]
        self.cache_paths = cache_paths or {}
        self._frames = {}

    def __len__(self):
        return int(self.ends[-1]) if self.train else len(self.ids)

    def frames(self, index):
        if index not in self._frames:
            sample_id = self.ids[index]
            self._frames[index] = load_clip_frames(
                self.root / sample_id, self.window_counts[index], self.cache_paths.get(sample_id)
            )
        return self._frames[index]

    def clip(self, index):
        return feature_windows(self.frames(index))

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self.train:
            clip = int(np.searchsorted(self.ends, index, side="right"))
            offset = index - (int(self.ends[clip-1]) if clip else 0)
            x = torch.from_numpy(self.frames(clip)[offset:offset + 5].reshape(-1).copy())
            return x, x.clone()
        return torch.from_numpy(self.clip(index)), torch.tensor(self.labels[index], dtype=torch.long)


def frame_cache_paths(config, processed_root, raw_inventory):
    if processed_root is None:
        return None
    cache_version = fingerprint({
        "format": "toycar-log-mel-f32-frames-v1",
        "preprocessing": config["dataset"]["preprocessing"],
        "platform": platform.platform(),
        "libsndfile": sf.__libsndfile_version__,
        "packages": {name: version(name) for name in ("numpy", "scipy", "librosa", "soundfile", "numba")},
    })
    cache_dir = Path(processed_root) / "toycar" / cache_version
    return {item["path"]: cache_dir / (item["sha256"] + ".npz") for item in raw_inventory}


def build(config, root, manifest_root, processed_root):
    archive = root / "dev_data_ToyCar.zip"
    root = root / "ToyCar"
    paths = sorted(root.glob("*/*.wav"))
    if not paths:
        raise FileNotFoundError(root)
    splits = {"train": [], "validation": [], "test": []}
    labels, machines, counts, strata = {}, {}, {}, {}
    crc = {}
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if entry.filename.endswith('.wav'):
                    key = '/'.join(entry.filename.split('/')[-2:])
                    if key in crc:
                        raise ValueError("Duplicate ToyCar archive path")
                    crc[key] = entry.CRC
    for path in paths:
        name = path.relative_to(root).as_posix()
        match = re.fullmatch(r"(normal|anomaly)_id_(0[1-4])_\d+\.wav", path.name)
        if not match or path.parent.name not in ("train", "test"):
            raise ValueError(f"Unexpected ToyCar path: {name}")
        label, machine = int(match[1] == "anomaly"), match[2]
        labels[name], machines[name] = label, machine
        audio, rate = sf.read(path, dtype="float32")
        if audio.ndim != 1 or rate != 16000 or len(audio) < 2048 or not np.isfinite(audio).all():
            raise ValueError(f"Invalid ToyCar audio: {name}")
        counts[name] = 1 + len(audio)//512 - 4
        if crc and (name not in crc or zlib.crc32(path.read_bytes()) != crc[name]):
            raise ValueError(f"ToyCar archive CRC mismatch: {name}")
        if path.parent.name == "train":
            if label:
                raise ValueError("Anomaly in ToyCar training folder")
            splits['train'].append(name)
        else:
            strata.setdefault((machine, label), []).append(name)
    if crc and set(crc) != set(labels):
        raise ValueError("ToyCar extracted WAV inventory differs from original archive")
    if set(machines.values()) != {'01','02','03','04'}:
        raise ValueError("Missing ToyCar machine IDs")
    for machine in ('01','02','03','04'):
        for label in (0,1):
            ids = ordered_split_ids('toycar-val', strata[(machine,label)])
            n = math.ceil(len(ids)/2)
            splits['validation'].extend(ids[:n]); splits['test'].extend(ids[n:])
    splits = {s: sorted(ids) for s,ids in splits.items()}
    raw_inventory = inventory(root, paths)
    cache_paths = frame_cache_paths(config, processed_root, raw_inventory)
    ds = {s: Clips(root, ids, [labels[i] for i in ids], counts, train=s=='train', cache_paths=cache_paths)
          for s,ids in splits.items()}
    per_device = {s: {m: [sum(machines[i]==m and labels[i]==c for i in ids) for c in (0,1)]
                     for m in ('01','02','03','04')} for s,ids in splits.items()}
    return finish(config, ds, splits, raw_inventory,
        {'labels': {s:[labels[i] for i in ids] for s,ids in splits.items()},
         'per_device_normal_anomaly': per_device, 'clip_window_counts': counts,
         'window_counts': {s:sum(counts[i] for i in ids) for s,ids in splits.items()},
         'archive_crc_verified': bool(crc), 'frontend': 'librosa 0.11.0 / soundfile 0.13.1',
         'evaluation': 'clip MSE over all windows/features; ROC-AUC per ID then mean of four'}, manifest_root)
