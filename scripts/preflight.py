import argparse
import importlib.metadata
import json
import platform
import sys

from _bootstrap import ROOT
from tinyfault.config import load_config, verify_sources
from tinyfault.utils.precision import configure_fp32, fp32_context, resolve_device
from tinyfault.utils.provenance import environment_info


def main():
    parser = argparse.ArgumentParser(
        description="Verify dependency pins and an actual FP32 device operation"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    expected = {
        "torch": "2.10.0",
        "numpy": "2.3.4",
        "PyYAML": "6.0.3",
        "pyarrow": "22.0.0",
        "filelock": "3.21.2",
    }
    issues = []
    if platform.python_version() != "3.12.12":
        issues.append(f"Python: expected 3.12.12, found {platform.python_version()}")
    for name, version in expected.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if actual is None or actual.split("+")[0] != version:
            issues.append(f"{name}: expected {version}, found {actual}")
    verify_sources(ROOT)
    for path in sorted((ROOT / "configs").glob("m*.yaml")):
        load_config(path)
    if issues:
        print(
            json.dumps(
                {"passed": False, "issues": issues, "gpu_verified": False}, indent=2
            )
        )
        return 2
    import torch

    configure_fp32()
    device = resolve_device(args.device)
    x = torch.ones(8, 8, device=device, dtype=torch.float32, requires_grad=True)
    with fp32_context(device):
        y = (x @ x).mean()
    y.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert y.dtype == x.grad.dtype == torch.float32
    print(
        json.dumps(
            {
                "passed": True,
                "operation": "FP32 matmul and backward",
                "device": str(device),
                "gpu_verified": device.type == "cuda",
                "environment": environment_info(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
