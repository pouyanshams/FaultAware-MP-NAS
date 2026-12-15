"""Run the frozen CPU D6 smoke campaign after verified M2 median Q1 parity."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from _bootstrap import ROOT
from m2_d6_accounting import sample_plan
from m2_d6_dataset import verify_raw
from m2_d6_evidence import VALIDATION_SAMPLES, verify_receipts, verify_supplemental
from m2_d6_ledger import (EventSink, Ledger, VERSION, campaign_lock, export_backup, receipt,
                          write_json_once)
from qat_campaign_summary import completed_rows, read_json
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets.common import file_hash
from tinyfault.datasets.frozen import build_frozen_bundle
from tinyfault.faults import FaultTrial, Trial
from tinyfault.faults.execution import _bindings
from tinyfault.faults.masks import independent_mask
from tinyfault.integer import IntegerSimulator
from tinyfault.integer.arithmetic import IntegerExecutionError
from tinyfault.integer.validation import load_validation_checkpoint
from tinyfault.tflm.selection import frozen_selection, median_validation_row
from tinyfault.utils.io import canonical_json, write_json
from tinyfault.utils.precision import configure_fp32
from tinyfault.utils.provenance import code_info, environment_info


D4_SOURCE_RECEIPT_SHA256 = "4554d270d42aa490655e3a5ff339d99d16a67749b15e2241ad95263a834ec67f"
FAULT_MODES = ("FM2", "FM3")
FAULT_BERS = ("0.00001", "0.0001", "0.001")
TRIALS_PER_CONDITION = 10


def live_parameter_digest(simulator):
    digest = hashlib.sha256()
    for step in simulator.steps:
        if step.operation is None:
            continue
        for spec, path in _bindings(simulator, step):
            value = step.operation
            for field in path:
                value = getattr(value, field)
            digest.update(canonical_json(spec.key).encode() + b"\0")
            digest.update(value.detach().contiguous().numpy().astype("<i4", copy=False).tobytes())
    return digest.hexdigest()


def performance(matrix, classes):
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    scores = {}
    for idx, label in enumerate(classes):
        correct = int(matrix[idx, idx])
        true, pred = int(actual[idx]), int(predicted[idx])
        scores[label] = {"precision": correct / pred if pred else 0.0, "recall": correct / true if true else 0.0,
                         "f1": 2 * correct / (true + pred) if true + pred else 0.0,
                         "true_count": true, "predicted_count": pred}
    return {"accuracy": float(np.trace(matrix) / matrix.sum()), "per_class": scores,
            "confusion_matrix": matrix.tolist()}


def compare_validation(simulator, batches, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    start = time.perf_counter()
    count = 0
    for codes, targets, ids in batches:
        prediction = simulator.run(codes, sample_ids=ids).argmax(1).numpy()
        matrix += np.bincount(targets * len(classes) + prediction, minlength=matrix.size).reshape(matrix.shape)
        count += len(ids)
    duration = time.perf_counter() - start
    return {**performance(matrix, classes), "samples_scored": count,
            "inference_seconds": duration, "inferences_per_second": count / duration}


def add_mask(sink, spec, sample, mask):
    for word in mask.words:
        bits = word.affected
        while bits:
            selected = bits & -bits
            sink.plan(sample, spec.key, spec.width, word.entry, selected.bit_length() - 1)
            bits ^= selected


def fault_batch(ledger, trial, plan, index, codes, targets, ids, classes, hook):
    attempt = ledger.begin(trial, index, ids)
    sink = EventSink(ledger, trial, attempt)
    hook("before_injection", index)
    planned_bits = 0
    if trial.mode == "FM2":
        for sample in ids:
            for spec in plan.eligible:
                mask = independent_mask(trial, sample, spec)
                add_mask(sink, spec, sample, mask)
                planned_bits += mask.affected_bits
        sink.flush()
    ledger.phase(attempt, "inference_started")
    emitted_applications = 0

    def record(event):
        nonlocal emitted_applications
        sink(event)
        if event["record_type"] == "execution_error":
            ledger.phase(attempt, "checked_rejection", {"checked_error": event["diagnostic"]})
        if event["record_type"] != "injection":
            return
        emitted_applications += 1
        if emitted_applications == 1:
            sink.flush()
            ledger.phase(attempt, "first_application_recorded")
            hook("after_injection", index)
        if emitted_applications == 2:
            hook("during_inference", index)

    start = time.perf_counter()
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    error = None
    checksum = None
    try:
        outputs = plan.run(codes, ids, log=record)
    except IntegerExecutionError as exc:
        error = exc.diagnostic
        if sink.errors != [error]:
            raise ValueError("D6 checked error and emitted diagnostic differ") from exc
    except Exception as exc:
        sink.flush()
        ledger.phase(attempt, "execution_interruption", {"type": type(exc).__name__, "reason": str(exc)})
        raise
    elapsed = time.perf_counter() - start
    if error is None:
        result = outputs.argmax(1).numpy()
        if set(sink.decisions) != set(ids) or any(
                sink.decisions[sample][1:] != (int(pred), sink.decisions[sample][0] != int(pred))
                for sample, pred in zip(ids, result, strict=True)):
            raise ValueError("D6 checked forward and decision log disagree")
        matrix += np.bincount(targets * len(classes) + result, minlength=matrix.size).reshape(matrix.shape)
        output_bytes = outputs.detach().contiguous().numpy()
        checksum = hashlib.sha256(output_bytes.tobytes()).hexdigest()
        samples = [(sample, "completed", int(target), int(pred), sink.decisions[sample][0],
                    hashlib.sha256(output_bytes[row].tobytes()).hexdigest())
                   for row, (sample, target, pred) in enumerate(zip(ids, targets, result, strict=True))]
    else:
        rejected = error["sample"]
        samples = [(sample, "checked_arithmetic_rejection" if sample == rejected else "batch_aborted",
                    int(target), None, None, None) for sample, target in zip(ids, targets, strict=True)]
    sink.flush()
    ledger.record_finished_attempt(attempt, samples, {"checked_error": error, "output_sha256": checksum})
    hook("before_result_commit", index)
    ledger.finish_batch(trial, index, attempt, {
        "state": "checked_arithmetic_rejection" if error is not None else "completed",
        "diagnostic": error, "output_sha256": checksum,
        "planned_transient_bits": planned_bits, "first_id_in_batch": ids[0], "samples": len(ids), "inference_seconds": elapsed,
        "confusion_matrix": matrix.tolist(),
    })


def fault_trials(simulator, batches, classes, provenance, baseline, ledger, trials, hook):
    clean_digest = live_parameter_digest(simulator)
    rows = []
    for trial in trials:
        if (row := ledger.trial_result(trial)) is not None:
            rows.append(row)
            continue
        previous = ledger.batch_results(trial)
        trial_id = trial.digest.hex()
        plan = FaultTrial(simulator, "M2", provenance["qat_checkpoint_sha256"], trial)
        eligible = sum(spec.entries * spec.width for spec in plan.eligible)
        if trial.mode == "FM3":
            sink = EventSink(ledger, trial)
            for spec in plan.eligible:
                add_mask(sink, spec, None, plan._persistent[spec.key])
            sink.flush()
        for index, (codes, targets, ids) in enumerate(batches):
            if index not in previous:
                fault_batch(ledger, trial, plan, index, codes, targets, ids, classes, hook)
        restored = live_parameter_digest(simulator)
        if restored != clean_digest:
            raise RuntimeError("Fault execution changed the clean D2 parameters")
        done = ledger.batch_results(trial)
        matrix = np.asarray([batch["confusion_matrix"] for batch in done.values()]).sum(axis=0)
        errors = [batch for batch in done.values() if batch["state"] == "checked_arithmetic_rejection"]
        count, scored = sum(batch["samples"] for batch in done.values()), int(matrix.sum())
        duration = sum(batch["inference_seconds"] for batch in done.values())
        metrics = performance(matrix, classes) if not errors else {"accuracy": None, "per_class": None}
        affected = ledger.db.execute("""
            SELECT count(*) FROM injections i JOIN streams s ON s.digest=i.stream WHERE s.trial=?
        """, (trial_id,)).fetchone()[0]
        if trial.mode == "FM2":
            eligible *= count
            expected_affected = sum(batch["planned_transient_bits"] for batch in done.values())
        else:
            expected_affected = sum(mask.affected_bits for mask in plan._persistent.values())
        if affected != expected_affected:
            raise ValueError("Durable unique injection IDs differ from the complete enumerated mask plan")
        drop = baseline["accuracy"] - metrics["accuracy"] if not errors else None
        row = {
            **metrics, "confusion_matrix": matrix.tolist(), "samples_attempted": count, "samples_scored": scored,
            "inference_seconds": duration, "inferences_per_second": scored / duration,
            "attempted_inferences_per_second": count / duration, "complete": not errors,
            "execution_errors": errors, "fault_model": trial.mode, "target_ber": trial.ber,
            "trial_index": trial.trial_index, "trial_sha256": trial_id, "eligible_bits": eligible,
            "injection_plan_enumerated": True, "affected_bits": affected, "realized_ber": affected / eligible, "clean_parameter_restored": True,
            "clean_parameter_sha256": restored, "accuracy_drop": drop,
            "absolute_accuracy_difference": abs(drop) if drop is not None else None,
        }
        ledger.finish_trial(trial, row)
        print(trial.mode, trial.ber, trial.trial_index, scored, metrics["accuracy"], flush=True)
        rows.append(row)
    return rows


def aggregate(rows):
    table = []
    for mode in FAULT_MODES:
        for ber in FAULT_BERS:
            group = [r for r in rows if (r["fault_model"], r["target_ber"]) == (mode, ber)]
            present = [r for r in group if r["complete"]]
            summary = {"fault_model": mode, "target_ber": ber, "attempted_trials": len(group),
                       "complete_trials": len(present)}
            for key in ("accuracy", "accuracy_drop", "realized_ber", "inferences_per_second", "inference_seconds"):
                evidence = present if key in ("accuracy", "accuracy_drop") else group
                values = [r[key] for r in evidence if r[key] is not None]
                summary[key] = {"mean": statistics.mean(values) if values else None,
                                "sample_std": statistics.stdev(values) if len(values) > 1 else None}
            table.append(summary)
    return table


def finish_receipt(output):
    paths = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS.txt").write_text("".join(
        f"{file_hash(path)}  {path.relative_to(output).as_posix()}\n" for path in paths), encoding="utf-8")


def write_dry_run(output, provenance, simulator, evidence):
    identities = [trial.digest.hex() for trial in frozen_trials(provenance["seed"])]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate D6 trial identity")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "readiness.json", {
        "status": "readiness_only", "fault_trials_executed": 0, "inferences_executed": 0,
        "provenance": provenance, "quantization_sha256": simulator.quantization_sha256,
        "validation_samples": VALIDATION_SAMPLES, "evidence": evidence,
        "trial_configuration": {"fault_models": list(FAULT_MODES), "ber": list(FAULT_BERS),
                                "trials_per_condition": TRIALS_PER_CONDITION, "verified_identities": len(identities)},
    })
    finish_receipt(output)
    return 0


@torch.no_grad()
def execute(args, *, hook=lambda *_: None):
    if not args.dry_run:
        require_production_gate(args)
    protected = (args.campaign_root, args.parity, args.data_root, args.supplemental_d2,
                 args.config, args.methodology_approval)
    for destination in (args.output, args.backup_dir):
        if destination is not None and any(
                path is not None and not disjoint_paths(destination, path) for path in protected):
            raise ValueError("D6 output must be separate from the original archive, datasets, and receipts")
    if args.backup_dir is not None and not disjoint_paths(args.output, args.backup_dir):
        raise ValueError("D6 backup and campaign output must be separate directories")
    verify_sources(ROOT)
    configure_fp32()
    if file_hash(args.d4_source_receipt) != D4_SOURCE_RECEIPT_SHA256:
        raise ValueError("D6 requires the verified D4 source receipt")
    verify_receipts(ROOT, args.d4_source_receipt)
    config = load_config(args.config)
    if config["model"]["id"] != "M2" or config.get("qat", {}).get("weight_bits") != 8:
        raise ValueError("D6 requires the frozen M2 Q1 configuration")
    rows = completed_rows(args.campaign_root, Path("M2", "Q1"))
    median = median_validation_row(rows)
    metadata = json.loads(median["metadata_json"])
    digest = metadata["best_checkpoint_sha256"]
    seed = args.campaign_root / "production/M2/Q1" / f"seed-{median['seed']}"
    proof = read_json(seed / "d2-agreement.json")
    legacy_valid = (proof["meets_d2"] is True and proof["samples"] == VALIDATION_SAMPLES
                    and proof["provenance"]["qat_checkpoint_sha256"] == digest)
    if not legacy_valid and args.supplemental_d2 is None:
        raise ValueError("The M2 validation-median Q1 checkpoint lacks verified full D2 agreement")
    if legacy_valid and args.supplemental_d2 is not None:
        raise ValueError("Duplicate valid D2 proof for the same checkpoint")
    if "parity.json" not in verify_receipts(args.parity, args.parity / "SHA256SUMS.txt"):
        raise ValueError("D6 requires a verified D3 parity receipt")
    parity = read_json(args.parity / "parity.json")
    ids, _, select_hash = frozen_selection(ROOT, "M2")
    if (parity["scope"] != "median_production_q1" or parity["bit_identical"] is not True
            or parity["selected_units"] != 1000 or parity["selection_sha256"] != select_hash
            or parity["provenance"]["qat_checkpoint_sha256"] != digest):
        raise ValueError("D6 requires exact real-input final D3 parity for the same Q1 checkpoint")
    bundle = build_frozen_bundle(config, raw_root=args.data_root)
    model, provenance = load_validation_checkpoint(seed / "checkpoints" / median["run_id"] / "best.pt", digest,
                                                    config, bundle)
    simulator = IntegerSimulator(model, config["dataset"]["input_shape"])
    if simulator.quantization_sha256 != parity["quantization_sha256"]:
        raise ValueError("D6 simulator disagrees with the verified D3 integer representation")
    evidence = {"mode": "archived", "checkpoint_sha256": digest, "samples": VALIDATION_SAMPLES,
                "integer_metric": proof["integer_metric"]}
    if args.supplemental_d2 is not None:
        evidence = verify_supplemental(args.supplemental_d2, args.campaign_root, median, proof,
                                       args.parity / "parity.json", provenance, simulator, ids,
                                       bundle.manifest, code_info(ROOT)["source_sha256"])
    raw = None if args.dry_run else verify_raw(config, args.data_root, bundle.manifest)
    dataset = bundle.datasets["validation"]
    if ids != bundle.manifest["splits"]["validation"] or len(dataset) != VALIDATION_SAMPLES:
        raise ValueError("D6 requires the complete frozen 4,445-item validation split")
    if args.dry_run:
        return write_dry_run(args.output, provenance, simulator, evidence)
    classes = config["dataset"]["classes"]
    batches = []
    offset = 0
    for features, target in DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False):
        batches.append((simulator.encode_input(features), target.numpy(), ids[offset:offset + len(target)]))
        offset += len(target)
    if offset != len(ids) or any(len(batch[2]) != len(batch[1]) for batch in batches):
        raise ValueError("D6 batch boundaries differ from the frozen validation IDs")
    return execute_campaign(simulator, batches, classes, provenance, evidence, raw, args, hook)


def disjoint_paths(first, second):
    a, b = first.resolve(), second.resolve()
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def require_production_gate(args):
    if not args.production_authorized or args.methodology_approval is None or args.backup_dir is None:
        raise ValueError("Production requires explicit authorization, a methodology approval receipt, and a backup directory")
    approved = read_json(args.methodology_approval)
    if (approved.get("approval") != "D6-M2-Q1-checked-arithmetic-methodology"
            or approved.get("revision") != 3 or approved.get("approved") is not True or not isinstance(approved.get("authorization_reference"), str)
            or not approved["authorization_reference"].strip()):
        raise ValueError("D6 checked-arithmetic methodology approval is missing or invalid")


def frozen_trials(seed):
    return [Trial(seed, index, mode, ber)
            for mode in FAULT_MODES for ber in FAULT_BERS for index in range(TRIALS_PER_CONDITION)]


def execute_campaign(simulator, batches, classes, provenance, evidence, raw, args, hook):
    trials = frozen_trials(provenance["seed"])
    if len(trials) != len({trial.digest for trial in trials}) or np.__version__ != "2.3.4":
        raise ValueError("D6 requires unique frozen trial identities and NumPy 2.3.4")
    if not batches:
        raise ValueError("D6 requires the frozen validation batches")
    output = args.output.resolve()
    backup = args.backup_dir.resolve()
    environment = environment_info("cpu")
    identity = {"schema": VERSION, "provenance": provenance,
                "validation_ids_sha256": raw["validation_ids_sha256"],
                "quantization_sha256": simulator.quantization_sha256, "rng": "numpy2.3.4-PCG64",
                "trial_sha256": [trial.digest.hex() for trial in trials]}
    metadata = {
        "identity": identity, "validation_ids": [sample for _, _, ids in batches for sample in ids],
        "environment": environment, "evidence": evidence,
        "raw": {key: value for key, value in raw.items() if key != "verification_seconds"},
        "execution_sources": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "m2_fault_smoke.py", "m2_d6_ledger.py", "m2_d6_dataset.py", "m2_d6_accounting.py")},
        "batch_size": len(batches[0][2]), "batch_count": len(batches), "classes": classes,
        "methodology_approval": read_json(args.methodology_approval),
        "methodology_approval_sha256": file_hash(args.methodology_approval),
        "backup_parent": str(backup),
    }
    if sample_plan(metadata, metadata["validation_ids"]) != tuple(tuple(ids) for _, _, ids in batches):
        raise ValueError("Materialized batches differ from the original ordered plan")
    with campaign_lock(output, args.resume):
        ledger_path = output / "ledger.sqlite3"
        with Ledger(ledger_path, metadata, trials) as ledger:
            write_json_once(output / "provenance.json", metadata)
            clean = output / "clean.json"
            baseline = read_json(clean) if clean.is_file() else compare_validation(simulator, batches, classes)
            if baseline["accuracy"] != evidence["integer_metric"]:
                raise ValueError("Clean baseline differs from the verified D2 metric")
            write_json_once(clean, baseline)
            rows = fault_trials(simulator, batches, classes, provenance, baseline, ledger, trials, hook)
            reconciliation = ledger.reconcile(len(batches))
        summary = aggregate(rows)
        write_json_once(output / "trials.json", rows)
        write_json_once(output / "summary.json", {
            "legacy_complete_trial_statistics": summary, "checked_failure_methodology_applied": False,
            "note": "Unapproved quality, detection and recovery estimands are not calculated. "
                    "Use raw outcome counts and disclose the legacy complete-trial denominators.",
        })
        write_json_once(output / "reconciliation.json", reconciliation)
        members = receipt(output, ("ledger.sqlite3", "provenance.json", "clean.json", "trials.json", "summary.json",
                                   "reconciliation.json"))
        backup_result = export_backup(output, backup, reconciliation["campaign_id"], members, hook)
        write_json_once(output / "backup.json", backup_result)
    # A complete ledger can still contain scientific checked-arithmetic failures.
    return 0 if all(row["complete"] for row in rows) else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "campaign-root", "data-root", "parity", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--d4-source-receipt", type=Path, default=ROOT / "results/week2-d4-cpu-20261211/source.sha256")
    parser.add_argument("--supplemental-d2", type=Path, action="append", default=[],
                        help="Directory holding the registered supplemental D2 receipt and evidence")
    parser.add_argument("--dry-run", action="store_true", help="Verify readiness without inference or fault trials")
    parser.add_argument("--backup-dir", type=Path, help="Independent local backup parent")
    parser.add_argument("--resume", action="store_true", help="Continue the same receipt-bound output directory")
    parser.add_argument("--production-authorized", action="store_true", help="Confirm explicit production authorization")
    parser.add_argument("--methodology-approval", type=Path, help="Reviewed checked-arithmetic analysis receipt")
    args = parser.parse_args(argv)
    if len(args.supplemental_d2) > 1:
        parser.error("duplicate supplemental D2 proof")
    args.supplemental_d2 = next(iter(args.supplemental_d2), None)
    return args


def main():
    return execute(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
