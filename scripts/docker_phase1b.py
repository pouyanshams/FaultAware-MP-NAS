"""Host-side Docker verification with retained commands, outputs and exit codes.

CPU is the default. --device cuda is restricted to the NVIDIA Linux x86_64 host.
Every smoke command runs in a separate disposable container on a shared volume.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = "python:3.12.12-slim"
DIGEST = "sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and (platform.system() != "Linux" or platform.machine() != "x86_64"):
        parser.error("GPU verification requires the intended NVIDIA Linux x86_64 cloud host")
    output = ROOT / "results/docker-phase1b"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "resumed").exists() or (output / "baseline").exists():
        parser.error("Existing smoke artifacts found; archive results/docker-phase1b before a fresh verification")
    evidence = {"started_utc": datetime.now(timezone.utc).isoformat(),
                "root": str(ROOT), "device": args.device, "passed": False,
                "gpu_verified": False, "commands": []}
    evidence_path = output / f"host-evidence-{args.device}.json"

    def run(command):
        index = len(evidence["commands"]) + 1
        print("+ " + shlex.join(command), flush=True)
        log = output / f"{args.device}-{index:02d}.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        print(log.read_text(), flush=True)
        evidence["commands"].append({"argv": command, "exit_code": result.returncode,
                                     "log": str(log.relative_to(ROOT))})
        evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(f"Command failed ({result.returncode}); see {log}")
        return log.read_text()

    try:
        repo_root = Path(run(["git", "rev-parse", "--show-toplevel"]).strip()).resolve()
        if repo_root != ROOT:
            raise RuntimeError(f"Unexpected repository root: {repo_root} (expected {ROOT})")
        git_sha = run(["git", "rev-parse", "HEAD"]).strip()
        git_status = run(["git", "status", "--porcelain"])
        run(["git", "log", "-1", "--oneline"])
        if not git_sha:
            raise RuntimeError("Host Git commit could not be determined")
        git_dirty = "true" if git_status.strip() else "false"
        evidence["source_provenance"] = {
            "git_sha": git_sha,
            "git_dirty": git_dirty == "true",
        }
        contract = json.loads((ROOT / "src/tinyfault/spec_contract.json").read_text())
        for name, expected in contract["sources"].items():
            assert hashlib.sha256((ROOT / "docs" / name).read_bytes()).hexdigest() == expected
        evidence["source_checksums"] = contract["sources"]
        run(["docker", "version"])
        run(["docker", "compose", "version"])
        run(["docker", "compose", "--profile", "gpu", "config", "--quiet"])
        base = json.loads(run(["docker", "image", "inspect", BASE]))[0]
        assert any(item.endswith("@" + DIGEST) for item in base["RepoDigests"]), "Cached base digest differs"
        assert base["Architecture"] == ("arm64" if args.device == "cpu" else "amd64")
        service = "cpu" if args.device == "cpu" else "gpu"
        compose = ["docker", "compose", "--profile", "gpu"]
        # Prefer the verified cached tag; --pull=false is explicit. BuildKit may
        # still contact registry metadata; report any failure without changing pins.
        run(["docker", "build", "--pull=false", "--platform",
             "linux/arm64" if args.device == "cpu" else "linux/amd64",
             "--file", f"Dockerfile.{service}", "--tag", f"tinyfault:phase1b-{service}",
             "--build-arg", "PYTHON_BASE=" + BASE,
             "--build-arg", "TINYFAULT_GIT_SHA=" + git_sha,
             "--build-arg", "TINYFAULT_GIT_DIRTY=" + git_dirty, "."])
        run(["docker", "image", "inspect", f"tinyfault:phase1b-{service}"])
        container = compose + ["run", "--rm", "--no-deps", service]
        if args.device == "cuda":
            run(["nvidia-smi"])
            run(container + ["nvidia-smi"])
        run(container + ["python", "-m", "pip", "check"])
        run(container + ["python", "-m", "pip", "freeze", "--all"])
        run(container + ["python", "scripts/capture_environment.py", "--output", "/output/environment.json"])
        run(container + ["python", "-m", "unittest", "discover", "-s", "tests", "-v"])
        run(container + ["python", "scripts/verify_phase1.py", "--device", args.device])
        smoke = ["python", "train.py", "--config", "configs/m1_resnet8.yaml", "--seed", "0",
                 "--device", args.device, "--smoke-test"]
        run(container + smoke + ["--output-root", "/output/baseline"])
        run(container + smoke + ["--output-root", "/output/resumed", "--stop-after-steps", "1"])
        run(container + ["python", "scripts/docker_resume_check.py", "paused"])
        checkpoint = (output / "resume-path.txt").read_text().strip()
        run(container + smoke + ["--output-root", "/output/resumed", "--resume", checkpoint])
        run(container + ["python", "scripts/docker_resume_check.py", "complete"])
        run(container + ["python", "-X", "pycache_prefix=/tmp/tinyfault-pycache", "-m", "compileall", "-q", "src", "scripts", "tests", "train.py"])
        evidence["passed"] = True
        evidence["gpu_verified"] = args.device == "cuda"
    except (OSError, RuntimeError, AssertionError, KeyError) as exc:
        evidence["error"] = str(exc)
        print(str(exc), file=sys.stderr)
    finally:
        evidence["finished_utc"] = datetime.now(timezone.utc).isoformat()
        evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
        print(evidence_path)
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
