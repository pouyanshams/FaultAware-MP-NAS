"""Strict floating-point policy, including checks inside the train loop."""

import os
from contextlib import contextmanager

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch


def configure_fp32():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Invalid CUBLAS_WORKSPACE_CONFIG for deterministic CUDA")
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def require_fp32_tensor(tensor, name):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
        raise TypeError(f"{name} must be a torch.float32 tensor")


def require_fp32_model(model):
    for name, value in list(model.named_parameters()) + list(model.named_buffers()):
        if value.is_floating_point():
            require_fp32_tensor(value, name)


@contextmanager
def fp32_context(device):
    if (
        torch.get_default_dtype() != torch.float32
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise RuntimeError("The strict FP32 global policy was changed")
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        yield


def resolve_device(name):
    if name not in ("cpu", "cuda", "mps"):
        raise ValueError("Device must be cpu, cuda, or mps")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable; GPU execution has not been verified"
        )
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable in this PyTorch process")
        for flag in ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH"):
            if os.environ.get(flag, "0") != "0":
                raise RuntimeError(f"Strict MPS FP32 requires {flag} to be unset or 0")
    return torch.device(name)
