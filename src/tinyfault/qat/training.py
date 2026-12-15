"""Build D1 components from a trusted Week 1 validation-selected checkpoint."""

import hashlib
import re
from pathlib import Path

from ..config import scientific_hash
from ..training.checkpoint import load_checkpoint
from ..training.reference import reference_components
from ..training.smoke import synthetic_components
from .config import reference_config
from .model import QATModel


def qat_components(config, bundle, *, seed, checkpoint=None, checkpoint_sha256=None,
                   resume=None, synthetic=False):
    reference = reference_config(config)
    if synthetic:
        components = synthetic_components(seed)
    else:
        components = reference_components(reference, bundle)
        if resume:
            checkpoint_sha256 = load_checkpoint(resume)["identity"].get("initial_fp32_sha256")
        if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256):
            raise ValueError("QAT requires a trusted FP32 checkpoint SHA-256")
        if not resume:
            if checkpoint is None:
                raise ValueError("QAT initialization requires the same seed's FP32 best checkpoint")
            with Path(checkpoint).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checkpoint_sha256:
                    raise ValueError("FP32 checkpoint SHA-256 mismatch")
                stream.seek(0)
                payload = load_checkpoint(stream)
            identity = payload["identity"]
            expected = {
                "seed": seed,
                "scientific_sha256": scientific_hash(reference),
                "split_sha256": components.split_sha256,
                "preprocess_sha256": components.preprocess_sha256,
                "is_synthetic": False,
            }
            state = payload["state"]
            if (any(identity.get(key) != value for key, value in expected.items())
                    or identity.get("diagnostic") or state["status"] != "running"
                    or state["best_epoch"] != state["epoch"] or state["best_epoch"] is None):
                raise ValueError("FP32 checkpoint is not the matching validation-selected seed")
            components.model.load_state_dict(payload["model"], strict=True)
        components.initial_fp32_sha256 = checkpoint_sha256

    components.model = QATModel(
        components.model, **config["qat"], initialize_clipping=resume is None
    )
    return components
