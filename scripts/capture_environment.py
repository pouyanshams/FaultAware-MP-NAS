import argparse
import subprocess

from _bootstrap import ROOT as ROOT
from tinyfault.utils.io import write_json
from tinyfault.utils.provenance import environment_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Capture actual environment metadata and a transitive pip freeze"
    )
    parser.add_argument("--output", default="results/environment.json")
    args = parser.parse_args()
    info = environment_info()
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        text=True,
        capture_output=True,
        check=False,
    )
    info["pip_freeze"] = result.stdout.splitlines() if result.returncode == 0 else None
    info["pip_freeze_error"] = result.stderr if result.returncode != 0 else None
    write_json(args.output, info)
    print(args.output)
