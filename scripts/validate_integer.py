"""Run a D2 validation-only comparison using a trusted frozen QAT checkpoint."""

import argparse
import json
from pathlib import Path
import sys

from _bootstrap import ROOT

from tinyfault.config import load_config, verify_sources
from tinyfault.datasets import build_dataset_bundle
from tinyfault.integer.arithmetic import IntegerExecutionError
from tinyfault.integer.validation import evaluate_validation, load_validation_checkpoint
from tinyfault.qat.config import reference_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-uncertified", action="store_true",
                        help="Run a checked diagnostic with uncertified ranges")
    args = parser.parse_args(argv)
    provenance = {}
    try:
        verify_sources(ROOT)
        config = load_config(args.config)
        if "qat" not in config:
            raise ValueError("D2 validation requires a Week 2 QAT configuration")
        bundle = build_dataset_bundle(reference_config(config), raw_root=args.data_root)
        model, provenance = load_validation_checkpoint(args.checkpoint, args.checkpoint_sha256, config, bundle)
        result = evaluate_validation(config, bundle, model, allow_uncertified=args.allow_uncertified)
        status = 0 if result["meets_d2"] else 1
    except IntegerExecutionError as exc:
        result, status = exc.diagnostic, 2
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    result["provenance"] = provenance
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
        except FileExistsError:
            print("ERROR: output path already exists", file=sys.stderr)
            return 2
    else:
        print(json.dumps(result, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
