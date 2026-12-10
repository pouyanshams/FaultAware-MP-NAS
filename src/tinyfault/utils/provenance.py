"""Record actual code/environment identity without inventing a Git hash."""

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

from .io import canonical_json


def environment_info(device=None):
    import torch

    packages = {}
    for name in (
        "torch",
        "numpy",
        "PyYAML",
        "pyarrow",
        "filelock",
        "torchvision",
        "torchaudio",
        "scipy",
        "librosa",
        "soundfile",
        "wfdb",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cuda_available = torch.cuda.is_available()
    cuda_devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "capability": [properties.major, properties.minor],
                    "total_memory_bytes": properties.total_memory,
                }
            )
    value = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": cuda_devices,
        "gpu_model": torch.cuda.get_device_name(torch.cuda.current_device())
        if cuda_available
        else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
        "executable": sys.executable,
    }
    if device is not None and torch.device(device).type == "mps":
        value["gpu_model"] = torch.backends.mps.get_name()
        value["mps"] = {
            "cores": torch.backends.mps.get_core_count(),
            "macos_version": platform.mac_ver()[0],
            "kernel_build": platform.version(),
            "recommended_memory_bytes": torch.mps.recommended_max_memory(),
            "math_flags": {
                key: os.environ.get(key)
                for key in (
                    "PYTORCH_ENABLE_MPS_FALLBACK",
                    "PYTORCH_MPS_FAST_MATH",
                    "PYTORCH_MPS_PREFER_METAL",
                )
            },
        }
    value["environment_id"] = hashlib.sha256(canonical_json(value).encode()).hexdigest()
    return value


def code_info(root):
    root = Path(root).resolve()

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    digest = hashlib.sha256()
    paths = [root / "train.py", root / "pyproject.toml"]
    for directory, pattern in (
        ("src", "*"),
        ("configs", "*.yaml"),
        ("requirements", "*.txt"),
    ):
        paths.extend(
            p
            for p in (root / directory).rglob(pattern)
            if p.is_file()
            and "__pycache__" not in p.parts
            and not any(part.endswith(".egg-info") for part in p.parts)
            and (directory != "src" or p.suffix in {".py", ".json"})
        )
    for name in ("week1-plan.md", "phase0-spec-v1.md"):
        paths.append(root / "docs" / name)
    for path in sorted(set(paths)):
        if path.is_file():
            digest.update(
                str(path.relative_to(root)).encode() + b"\0" + path.read_bytes()
            )
    # Docker images receive provenance from the host, where the real checkout
    # metadata is available. Keep Git as a fallback for local development.
    env_sha = os.environ.get("TINYFAULT_GIT_SHA", "").strip()
    env_dirty = os.environ.get("TINYFAULT_GIT_DIRTY", "").strip().lower()
    if env_sha and env_sha.lower() != "unknown":
        git_sha = env_sha
        if env_dirty in {"1", "true", "yes"}:
            git_dirty = True
        elif env_dirty in {"0", "false", "no"}:
            git_dirty = False
        else:
            git_dirty = None
    else:
        status = git("status", "--porcelain")
        git_sha = git("rev-parse", "HEAD")
        git_dirty = bool(status) if status is not None else None

    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "source_sha256": digest.hexdigest(),
    }
