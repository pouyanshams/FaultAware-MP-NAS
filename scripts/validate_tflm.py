"""Export a hash-verified Q1 checkpoint and run frozen D3 validation parity."""

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT

from tinyfault.config import load_config, scientific_hash, verify_sources
from tinyfault.datasets import build_dataset_bundle
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.validation import load_validation_checkpoint
from tinyfault.qat.config import reference_config
from tinyfault.tflm.export import export_q1
from tinyfault.tflm.parity import Comparison
from tinyfault.tflm.selection import frozen_selection, median_validation_row
from tinyfault.tflm.validation import selected_batches
from tinyfault.tracking.parquet import ParquetTracker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runner", required=True, help="Pinned native runner or Linux x86-64 container wrapper")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, help="Production Parquet ledger for final median-seed verification")
    args = parser.parse_args(argv)
    verify_sources(ROOT)
    config = load_config(args.config)
    qat = config.get("qat", {})
    if any(qat.get(f"{kind}_bits") != 8
           or any(bits != 8 for bits in qat.get(f"{kind}_overrides", {}).values())
           for kind in ("weight", "activation")):
        raise ValueError("D3 requires W8/A8 at every Q1 quantization site")
    model_id = config["model"]["id"]
    ids, selected, digest = frozen_selection(ROOT, model_id)
    bundle = build_dataset_bundle(reference_config(config), raw_root=args.data_root)
    model, provenance = load_validation_checkpoint(args.checkpoint, args.checkpoint_sha256, config, bundle)
    if args.cohort:
        cohort = [
            row for row in ParquetTracker(args.cohort).read()
            if row["model_id"] == model_id and row["config_sha256"] == scientific_hash(config)
            and row["split_sha256"] == provenance["split_sha256"]
            and row["preprocess_sha256"] == provenance["preprocess_sha256"]
            and not json.loads(row["metadata_json"]).get("identity", {}).get("diagnostic", False)
        ]
        median = median_validation_row(cohort)
        if (median["seed"], median["run_id"], median["best_epoch"], median["source_sha256"]) != (
            provenance["seed"], provenance["run_id"], provenance["epoch"], provenance["source_sha256"]
        ):
            raise ValueError("The checkpoint differs from the median seed's validation-selected checkpoint")
    simulator = IntegerSimulator(model, config["dataset"]["input_shape"])
    payload, mapping = export_q1(simulator, model_id)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model_path = (args.output_dir / "model.tflite").resolve()
    model_path.write_bytes(payload)
    mapping.update(selection_sha256=digest, selected_ids=selected, provenance=provenance)
    (args.output_dir / "mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    result = Comparison(simulator, mapping, [args.runner, str(model_path)]).run(
        selected_batches(bundle, ids, selected, model_id, config["training"]["batch_size"]),
    )
    result.update(scope="median_production_q1" if args.cohort else "preliminary",
                  model_sha256=mapping["model_sha256"], selection_sha256=digest,
                  quantization_sha256=mapping["quantization_sha256"], provenance=provenance)
    (args.output_dir / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "tensors"}, indent=2))
    return 0 if result["bit_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
