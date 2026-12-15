"""Run one frozen QAT seed, verify fresh-process recovery, and export its evidence."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import ROOT
from filelock import FileLock
from local_campaign import backup_seed, verify_backup
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets.common import file_hash
from tinyfault.datasets.frozen import build_frozen_bundle
from tinyfault.evaluation.once import read_test_ledger
from tinyfault.integer.validation import evaluate_validation, load_validation_checkpoint
from tinyfault.tracking.parquet import ParquetTracker
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.utils.io import write_json
from tinyfault.utils.precision import configure_fp32


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_child(command, log, deadline):
    remaining = deadline - time.monotonic() if deadline is not None else None
    if remaining is not None and remaining <= 0:
        return False
    with log.open("ab") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            child.terminate()
            code = child.wait()  # The trainer handles SIGTERM at a committed boundary.
            if code:
                raise subprocess.CalledProcessError(code, command)
            return False
        if code:
            raise subprocess.CalledProcessError(code, command)
    return True


def complete(args, config, output, last):
    checkpoint = load_checkpoint(last)
    run_id = checkpoint["run_id"]
    row, = ParquetTracker(output / "results/experiments.parquet").read()
    identity = json.loads(row["metadata_json"])["identity"]
    best = last.with_name("best.pt")
    best_sha = file_hash(best)
    ledger = last.with_name("test_evaluation.json")
    if (checkpoint["state"]["status"] != "complete" or row["run_id"] != run_id
            or row["status"] != "complete" or row["seed"] != args.seed
            or identity != checkpoint["identity"] or identity["evaluation_backend"] != "d2_integer"
            or best_sha != json.loads(row["metadata_json"])["best_checkpoint_sha256"]
            or best_sha != checkpoint["state"]["best_checkpoint_sha256"]):
        raise ValueError("Completed QAT tracking and checkpoint provenance differ")
    expected_test = {key: identity[key] for key in
                     ("config_sha256", "split_sha256", "test_split_sha256", "preprocess_sha256", "evaluation_backend")}
    expected_test.update(run_id=run_id, best_epoch=row["best_epoch"], checkpoint_sha256=best_sha,
                         metric_name=row["metric_name"])
    if read_test_ledger(ledger, expected_test) != row["test_metric"]:
        raise ValueError("QAT test ledger and tracking metric differ")
    comparison_path = output / "d2-agreement.json"
    if comparison_path.exists():
        comparison = read(comparison_path)
    else:
        configure_fp32()
        bundle = build_frozen_bundle(config, raw_root=args.data_root, processed_root=args.processed_root)
        model, provenance = load_validation_checkpoint(best, best_sha, config, bundle)
        comparison = evaluate_validation(config, bundle, model)
        comparison["provenance"] = provenance
        write_json(comparison_path, comparison)
    if (comparison["integer_metric"] != row["validation_metric"]
            or comparison["provenance"]["qat_checkpoint_sha256"] != best_sha):
        raise ValueError("Independent D2 metric or selected checkpoint differs from training records")
    write_json(output / "result.json", row)
    files = [path for path in output.rglob("*") if path.is_file() and not path.name.endswith(".lock")]
    backup_seed(output, args.backup_root, args.seed, row, sorted(files))
    verified = verify_backup(args.backup_root)
    print(json.dumps({"run_id": run_id, "status": "complete", "d2_agreement": comparison["meets_d2"],
                      "backup_sha256": verified["archive_sha256"]}), flush=True)


def execute(args):
    verify_sources(ROOT)
    config = load_config(args.config)
    if "qat" not in config:
        raise ValueError("The campaign requires a frozen QAT configuration")
    output = args.output_root.resolve()
    backup = args.backup_root.resolve()
    if backup == output or backup.is_relative_to(output) or output.is_relative_to(backup):
        raise ValueError("The seed and backup directories must be separate")
    if args.stop_after_seconds is not None and args.stop_after_seconds <= 0:
        raise ValueError("The launch time budget must be positive")
    deadline = time.monotonic() + args.stop_after_seconds if args.stop_after_seconds is not None else None
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "campaign.lock"), timeout=0):
        if backup.exists():
            verified = verify_backup(backup)
            if verified["seed"] != args.seed or any(
                not (output / name).is_file() or file_hash(output / name) != entry["sha256"]
                for name, entry in verified["files"].items()
            ):
                raise ValueError("Existing backup differs from the completed run")
            return
        command = [sys.executable, str(ROOT / "train.py"), "--config", str(args.config), "--seed", str(args.seed),
                   "--device", args.device, "--data-root", str(args.data_root), "--output-root", str(output)]
        if args.processed_root is not None:
            command += ["--processed-root", str(args.processed_root)]
        last = list(output.glob("checkpoints/*/last.pt"))
        if not last:
            if list(output.glob("checkpoints/*")):
                raise ValueError("Campaign directory contains an incomplete run without a last checkpoint")
            run_child(command + ["--fp32-checkpoint", str(args.fp32_checkpoint),
                      "--fp32-checkpoint-sha256", args.fp32_checkpoint_sha256, "--stop-after-steps", "15"],
                      output / "initial-process.log", deadline)
            last = list(output.glob("checkpoints/*/last.pt"))
        if not last and deadline is not None and time.monotonic() >= deadline:
            return
        if len(last) != 1:
            raise ValueError("Expected a single recoverable run in this seed directory")
        last, = last
        paused = load_checkpoint(last)
        if (paused["identity"]["seed"] != args.seed
                or paused["identity"]["initial_fp32_sha256"] != args.fp32_checkpoint_sha256):
            raise ValueError("Existing run does not match the selected seed and initializer")
        resume = command + ["--resume", str(last)]
        recovery = output / "recovery.json"
        if not recovery.exists():
            initial_step = paused["state"]["global_step"]
            if not run_child(resume + ["--stop-after-steps", str(initial_step + 1)],
                             output / "fresh-process.log", deadline):
                return
            restored = load_checkpoint(last)
            if (restored["identity"] != paused["identity"] or restored["run_id"] != paused["run_id"]
                    or restored["state"]["global_step"] != initial_step + 1
                    or restored["state"]["status"] != "paused"):
                raise ValueError("Fresh process did not restore the recovery boundary")
            write_json(recovery, {"run_id": restored["run_id"], "paused_at_step": initial_step,
                                  "restored_step_plus_one": initial_step + 1, "sha256": file_hash(last)})
        if load_checkpoint(last)["state"]["status"] != "complete":
            run_child(resume, output / "training-process.log", deadline)
            if load_checkpoint(last)["state"]["status"] != "complete":
                print(json.dumps({"status": "time_budget_paused", "checkpoint": str(last)}), flush=True)
                return
        complete(args, config, output, last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "data-root", "output-root", "backup-root", "fp32-checkpoint"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--fp32-checkpoint-sha256", required=True)
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--device", required=True, choices=("cpu", "cuda", "mps"))
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--stop-after-seconds", type=int)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
