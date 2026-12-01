"""Strict verification: missing dependencies and skipped tests are failures."""

import argparse
import subprocess
import sys
import unittest

from _bootstrap import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts/preflight.py"), "--device", args.device],
        check=False,
    )
    if check.returncode:
        return check.returncode
    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
