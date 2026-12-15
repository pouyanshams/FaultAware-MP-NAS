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
        description="Frozen FP32 and QAT reference models and independent training diagnostics"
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
        "--stop-after-steps", type=int, help="Pause QAT or a synthetic run after a committed optimizer step"
    )
    value.add_argument("--diagnostic-epochs", type=int, help="Bounded validation-only QAT diagnostic")
    value.add_argument("--qat-integer-smoke", action="store_true",
                       help="Exercise integer validation and final test using a separate synthetic M1 fixture")
    value.add_argument("--fp32-checkpoint", type=Path, help="Trusted same-seed FP32 best checkpoint for QAT")
    value.add_argument("--fp32-checkpoint-sha256", help="Recorded SHA-256 of the QAT initializer")
    value.add_argument("--deployment-forward", action="store_true",
                       help="Use the versioned CPU deployment forward for M2, M3, or M5 (M2 evaluation only)")
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        root = Path(__file__).resolve().parents[2]
        config = load_config(args.config)
        is_qat = "qat" in config
        verify_sources(root)
        seeds = selected_seeds(args.seed_protocol, args.seed)
        if args.resume and args.seed is None:
            raise ValueError("--resume requires an explicit --seed")
        if args.qat_integer_smoke and (not is_qat or not args.smoke_test or args.diagnostic_epochs is not None):
            raise ValueError("--qat-integer-smoke requires a QAT config and --smoke-test, without --diagnostic-epochs")
        qat_production = is_qat and not args.smoke_test and args.diagnostic_epochs is None
        if args.stop_after_steps is not None and (
            not (args.smoke_test or is_qat)
            or args.stop_after_steps < 1
        ):
            raise ValueError(
                "--stop-after-steps requires a synthetic or QAT run and a positive integer"
            )
        if not is_qat and any(
            value is not None for value in (args.diagnostic_epochs, args.fp32_checkpoint, args.fp32_checkpoint_sha256)
        ):
            raise ValueError("QAT diagnostic and initialization options require a QAT configuration")
        if args.smoke_test and config["model"]["id"] != "M1":
            raise ValueError(
                "The synthetic fixture exercises the infrastructure through the M1 recipe only; it is not a reference model"
            )
        device = args.device or config["runtime"]["device"]
        output = args.output_root or Path(config["runtime"]["output_root"])
        if args.deployment_forward and (
            not is_qat or args.smoke_test or device != "cpu" or config["model"]["id"] not in ("M2", "M3", "M5")
        ):
            raise ValueError("--deployment-forward requires a real CPU M2, M3, or M5 QAT configuration")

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
        if is_qat:
            if args.output_root is None:
                raise ValueError("QAT requires an explicit --output-root")
            if not args.smoke_test and args.seed is None:
                raise ValueError("A real QAT run requires an explicit --seed matching its FP32 initializer")
            if args.diagnostic_epochs is not None and not (
                1 <= args.diagnostic_epochs <= (2 if args.smoke_test else config["training"]["epochs"])
            ):
                raise ValueError("Diagnostic epoch budget is outside the selected recipe")
            if (args.smoke_test or args.resume) and (
                args.fp32_checkpoint is not None or args.fp32_checkpoint_sha256 is not None
            ):
                raise ValueError("FP32 initialization applies only to a new real-data QAT run")
            if not args.smoke_test and not args.resume and (
                args.fp32_checkpoint is None or args.fp32_checkpoint_sha256 is None
            ):
                raise ValueError("A new QAT run requires --fp32-checkpoint and --fp32-checkpoint-sha256")
        from .utils.precision import configure_fp32, resolve_device
        from .utils.seeds import seed_everything

        configure_fp32()
        resolve_device(device)
        bundle = None
        if qat_production:
            from .datasets.frozen import build_frozen_bundle

            if args.manifest_root is not None:
                raise ValueError("Production QAT uses the published manifests; --manifest-root is a diagnostic export option")
            bundle = build_frozen_bundle(config, raw_root=args.data_root, processed_root=args.processed_root)
        elif not args.smoke_test:
            from .datasets import build_dataset_bundle

            bundle = build_dataset_bundle(
                config, raw_root=args.data_root, manifest_root=args.manifest_root,
                processed_root=args.processed_root,
            )
        from .training.engine import TrainingSession
        from .training.smoke import synthetic_components
        from .training.reference import reference_components

        resolve_device(device)
        session_options = (
            {"diagnostic_epochs": args.diagnostic_epochs} if args.diagnostic_epochs is not None else {}
        )
        for seed in seeds:
            seed_everything(seed)
            if args.qat_integer_smoke:
                from .training.smoke import integer_smoke_components

                components = integer_smoke_components(config, seed)
            elif is_qat:
                from .qat.training import qat_components

                components = qat_components(
                    config, bundle, seed=seed, checkpoint=args.fp32_checkpoint,
                    checkpoint_sha256=args.fp32_checkpoint_sha256, resume=args.resume,
                    synthetic=args.smoke_test,
                )

                if args.deployment_forward:
                    from .qat.deployment import DeploymentForward

                    components.model.deployment_forward = DeploymentForward(config["model"]["id"])
                if qat_production:
                    from .training.qat_evaluation import attach_integer_evaluation

                    attach_integer_evaluation(components, config, bundle)
            else:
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
                **session_options,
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
