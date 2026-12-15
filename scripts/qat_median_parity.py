"""Run frozen D3 parity on an actual validation-median Q1 checkpoint."""

import argparse
import json
import platform
from pathlib import Path

from _bootstrap import ROOT
from qat_campaign_summary import completed_rows
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets.common import file_hash
from tinyfault.datasets.frozen import build_frozen_bundle
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.validation import load_validation_checkpoint
from tinyfault.tflm.export import export_q1
from tinyfault.tflm.parity import Comparison
from tinyfault.tflm.selection import frozen_selection, median_validation_row
from tinyfault.tflm.validation import selected_batches
from tinyfault.utils.io import write_json
from tinyfault.utils.precision import configure_fp32


RUNNER_SHA256 = "5b8e51dae86852376ccc6f93cd404f3a297c601e7f3e9c0bd0dd484abec3eeff"
VALIDATION_IMAGE = "debian@sha256:d5d3f9c23164ea16f31852f95bd5959aad1c5e854332fe00f7b3a20fcc9f635c"


def runner_command(runner, model):
    if (platform.system(), platform.machine()) == ("Linux", "x86_64"):
        return [str(runner), str(model)]
    return ["docker", "run", "--rm", "-i", "--pull=never", "--log-driver=none", "--network=none",
            "--platform=linux/amd64", "-v", f"{runner}:/work/reference:ro", "-v", f"{model}:/work/model.tflite:ro",
            VALIDATION_IMAGE, "/work/reference", "/work/model.tflite"]


def execute(args):
    verify_sources(ROOT)
    configure_fp32()
    runner = args.runner.resolve()
    if file_hash(runner) != RUNNER_SHA256:
        raise ValueError("The TFLM runner differs from the verified D3 reference build")
    config = load_config(args.config)
    model_id = config["model"]["id"]
    rows = completed_rows(args.campaign_root, Path(model_id, "Q1"))
    median = median_validation_row(rows)
    metadata = json.loads(median["metadata_json"])
    if metadata["config"] != config:
        raise ValueError("D3 configuration differs from the median Q1 seed's frozen configuration")
    checkpoint = (args.campaign_root / "production" / model_id / "Q1" / f"seed-{median['seed']}"
                  / "checkpoints" / median["run_id"] / "best.pt")
    bundle = build_frozen_bundle(config, raw_root=args.data_root, processed_root=args.processed_root)
    model, provenance = load_validation_checkpoint(checkpoint, metadata["best_checkpoint_sha256"], config, bundle)
    if (provenance["run_id"], provenance["seed"], provenance["epoch"]) != (
            median["run_id"], median["seed"], median["best_epoch"]):
        raise ValueError("Selected D3 checkpoint differs from the validation-median Q1 seed")
    ids, chosen, selection_sha256 = frozen_selection(ROOT, model_id)
    simulator = IntegerSimulator(model, config["dataset"]["input_shape"])
    payload, mapping = export_q1(simulator, model_id)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_file = output / "model.tflite"
    model_file.write_bytes(payload)
    mapping.update(selection_sha256=selection_sha256, selected_ids=chosen, provenance=provenance)
    write_json(output / "mapping.json", mapping)
    comparator = Comparison(simulator, mapping, runner_command(runner, model_file))
    samples = selected_batches(bundle, ids, chosen, model_id, config["training"]["batch_size"])
    report = comparator.run(samples)
    report.update(scope="median_production_q1", selection_sha256=selection_sha256, selected_units=len(chosen),
                  runner_sha256=RUNNER_SHA256, model_sha256=mapping["model_sha256"],
                  quantization_sha256=mapping["quantization_sha256"], provenance=provenance)
    write_json(output / "parity.json", report)
    (output / "SHA256SUMS.txt").write_text("".join(
        f"{file_hash(path)}  {path.name}\n" for path in sorted(output.iterdir())), encoding="utf-8")
    return 0 if report["bit_identical"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "campaign-root", "data-root", "runner", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path)
    return execute(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
