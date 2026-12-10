import argparse
import json
import sys
from pathlib import Path

from .config import (
    config_hash,
    load_config,
    scientific_hash,
    selected_seeds,
    verify_sources,
)


def parser():
    value = argparse.ArgumentParser(
        description="Frozen FP32 reference models and explicitly separate synthetic smoke tests"
    )
    value.add_argument("--config", required=True, type=Path)
    value.add_argument(
        "--seed",
        type=int,
        help="One seed; if omitted, run all seeds in the selected protocol sequentially",
    )
    value.add_argument("--seed-protocol", choices=("five", "three"), default="five")
    value.add_argument("--device", choices=("cpu", "cuda", "mps"))
    value.add_argument("--output-root", type=Path)
    value.add_argument("--data-root", type=Path, help="External raw dataset root (or TINYFAULT_DATA_ROOT)")
    value.add_argument("--manifest-root", type=Path, help="Generated dataset metadata destination")
    value.add_argument("--processed-root", type=Path, help="Optional versioned ToyCar feature cache")
    value.add_argument(
        "--resume", type=Path, help="Trusted local checkpoints/<run_id>/last.pt only"
    )
    value.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print configuration; create no training artifacts",
    )
    value.add_argument(
        "--smoke-test",
        action="store_true",
        help="Explicit synthetic infrastructure exercise, restricted to M1 config",
    )
    value.add_argument(
        "--stop-after-steps", type=int, help="Synthetic-only interruption test"
    )
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        root = Path(__file__).resolve().parents[2]
        config = load_config(args.config)
        verify_sources(root)
        seeds = selected_seeds(args.seed_protocol, args.seed)
        if args.resume and args.seed is None:
            raise ValueError("--resume requires an explicit --seed")
        if args.stop_after_steps is not None and (
            not args.smoke_test or args.stop_after_steps < 1
        ):
            raise ValueError(
                "--stop-after-steps requires --smoke-test and a positive integer"
            )
        if args.smoke_test and config["model"]["id"] != "M1":
            raise ValueError(
                "The synthetic fixture exercises the infrastructure through the M1 recipe only; it is not a reference model"
            )
        device = args.device or config["runtime"]["device"]
        output = args.output_root or Path(config["runtime"]["output_root"])
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "status": "configuration_validated_only",
                        "model_id": config["model"]["id"],
                        "seeds": seeds,
                        "seed_protocol": args.seed_protocol,
                        "device_requested": device,
                        "config_sha256": config_hash(config),
                        "scientific_sha256": scientific_hash(config),
                        "gpu_verified": False,
                        "config": config,
                    },
                    indent=2,
                )
            )
            return 0
        from .utils.precision import configure_fp32, resolve_device
        from .utils.seeds import seed_everything

        configure_fp32()
        resolve_device(device)
        bundle = None
        if not args.smoke_test:
            from .datasets import build_dataset_bundle

            bundle = build_dataset_bundle(
                config, raw_root=args.data_root, manifest_root=args.manifest_root,
                processed_root=args.processed_root,
            )
        from .training.engine import TrainingSession
        from .training.smoke import synthetic_components
        from .training.reference import reference_components

        resolve_device(device)
        for seed in seeds:
            seed_everything(seed)
            components = synthetic_components(seed) if args.smoke_test else reference_components(config,bundle)
            session = TrainingSession(
                config,
                components,
                repo_root=root,
                output_root=output,
                seed=seed,
                seed_protocol=args.seed_protocol,
                device=device,
                resume=args.resume,
                is_synthetic=args.smoke_test,
            )
            result = session.run(stop_after_steps=args.stop_after_steps)
            print(
                json.dumps(
                    {
                        "run_id": result["run_id"],
                        "status": result["status"],
                        "is_synthetic": args.smoke_test,
                        "checkpoint": str(session.last_path),
                    },
                    indent=2,
                )
            )
        return 0
    except (ValueError, RuntimeError, NotImplementedError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
