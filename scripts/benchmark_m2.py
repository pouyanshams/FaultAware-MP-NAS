"""Bounded real-data Speech Commands training diagnostic on a single Kaggle T4."""

import argparse
import json
from pathlib import Path
import statistics
import time

from _bootstrap import ROOT
import torch
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets import build_dataset_bundle
from tinyfault.evaluation.aggregate import aggregate_records
from tinyfault.tracking.parquet import ParquetTracker
from tinyfault.training.engine import TrainingSession
from tinyfault.training.reference import reference_components
from tinyfault.utils.io import write_json
from tinyfault.utils.precision import configure_fp32, resolve_device
from tinyfault.utils.seeds import seed_everything

STEPS, WARMUP = 30, 5


def require_validation(report, bundle):
    m2 = report.get("datasets", {}).get("speech_commands", {})
    if (report.get("speech_commands_v2") != "PASS" or m2.get("status") != "PASS"
            or m2.get("split_sha256") != bundle.split_sha256
            or m2.get("preprocess_sha256") != bundle.preprocess_sha256):
        raise ValueError("An official-data validation PASS with matching M2 fingerprints is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.resolve().is_relative_to(args.data_root.resolve()):
            raise ValueError("Choose a fresh diagnostic directory outside the raw dataset root")
        verify_sources(ROOT)
        configure_fp32()
        resolve_device("cuda")
        gpu = torch.cuda.get_device_name()
        if torch.cuda.device_count() != 1 or "Tesla T4" not in gpu:
            raise ValueError("Expose exactly one Kaggle Tesla T4 to this process")
        torch.set_num_threads(4)
        config = load_config(ROOT / "configs/m2_dscnn.yaml")
        start = time.perf_counter()
        bundle = build_dataset_bundle(config, raw_root=args.data_root)
        setup_seconds = time.perf_counter() - start
        report = json.loads(args.validation_report.read_text())
        require_validation(report, bundle)

        seed_everything(0)
        components = reference_components(config, bundle)

        def no_evaluation(*_):
            raise RuntimeError("The bounded timing harness must stop before any evaluation")

        components.evaluate = no_evaluation
        times = []
        previous = time.perf_counter()

        def progress(event):
            nonlocal previous
            if event["event"] == "step":
                torch.cuda.synchronize()
                now = time.perf_counter()
                times.append(now - previous)
                previous = now
                if event["step"] % 5 == 0:
                    print(f"M2 T4 diagnostic update {event['step']}/{STEPS}", flush=True)

        args.output.mkdir(parents=True, exist_ok=False)
        session = TrainingSession(config, components, repo_root=ROOT, output_root=args.output,
                                  seed=0, device="cuda", diagnostic_epochs=1, progress=progress)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        previous = time.perf_counter()
        record = session.run(stop_after_steps=STEPS)
        tracker = ParquetTracker(args.output / "results/experiments.parquet")
        if record["status"] != "paused" or len(times) != STEPS or aggregate_records(tracker.read()):
            raise ValueError("Diagnostic did not stop at the required safe boundary")
        mean = statistics.mean(times[WARMUP:])
        batches_per_epoch = session.sampler.batch_count
        result = {
            "status": "PASS", "diagnostic_only": True, "steps": STEPS, "warmup_steps": WARMUP,
            "median_batch_seconds": statistics.median(times[WARMUP:]),
            "mean_batch_seconds": mean, "batch_seconds": times, "batches_per_epoch": batches_per_epoch,
            "projected_seed_training_seconds_excluding_validation": mean * batches_per_epoch * config["training"]["epochs"],
            "data_setup_seconds": setup_seconds, "gpu_model": gpu,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "validation_report": str(args.validation_report.resolve()),
            "identity": session.identity, "checkpoint": str(session.last_path),
        }
        write_json(args.output / "benchmark.json", result)
        print(json.dumps(result, indent=2))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
