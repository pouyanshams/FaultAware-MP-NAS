"""Split decisions never consume the training random-number streams."""

import hashlib
import random

import numpy as np
import torch

from ..config import SPLIT_SEED


def split_key(namespace, sample_id, split_seed=SPLIT_SEED):
    return hashlib.sha256(
        f"{split_seed}|{namespace}|{sample_id}".encode("utf-8")
    ).digest()


def ordered_split_ids(namespace, ids, split_seed=SPLIT_SEED):
    return sorted(ids, key=lambda x: (split_key(namespace, str(x), split_seed), str(x)))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng(device=None):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }
    if device is not None and torch.device(device).type == "mps":
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state, device=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        if (
            not torch.cuda.is_available()
            or len(state["torch_cuda"]) != torch.cuda.device_count()
        ):
            raise ValueError("CUDA RNG topology changed; exact resume is unavailable")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
    if device is not None and torch.device(device).type == "mps":
        if "torch_mps" not in state:
            raise ValueError("MPS RNG state missing from checkpoint")
        torch.mps.set_rng_state(state["torch_mps"].cpu())


def seed_worker(worker_id):
    """For future loaders; current exact-resume contract rejects num_workers>0."""
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
