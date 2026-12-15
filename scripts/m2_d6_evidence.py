"""Receipt-bound supplemental D2 evidence for the frozen M2 D6 runner."""

import hashlib
import json
import math
from pathlib import Path
import re

from local_campaign import verify_backup
from tinyfault.datasets.common import file_hash, fingerprint
from tinyfault.integer.graph import SIMULATOR_VERSION
from tinyfault.qat.model import QUANTIZATION_VERSION


SUPPLEMENTAL_RECEIPT_SHA256 = "6d32f90d494cc667611763b1b9c98f0cad0df85672757e50e6f5bdc96b9865d7"
VALIDATION_SAMPLES = 4445
EVIDENCE_FILES = {"proof.json", "validation.json", "validation-inputs.json"}
SHA256 = re.compile(r"[0-9a-f]{64}")


def unique_object(pairs):
    value = {}
    for key, member in pairs:
        if key in value:
            raise ValueError(f"Duplicate evidence key: {key}")
        value[key] = member
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_attested_json(path, digest):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, f"Evidence SHA-256 differs for {path.name}")
    value = json.loads(content, object_pairs_hook=unique_object)
    require(isinstance(value, dict), f"Invalid evidence object: {path.name}")
    return value


def verify_receipts(root, receipt, *, expected_sha256=None):
    root = Path(root).resolve()
    content = receipt.read_bytes()
    if expected_sha256 is not None:
        require(hashlib.sha256(content).hexdigest() == expected_sha256, "Original campaign receipt SHA-256 differs")
    files = {}
    for line in content.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        member = root / path
        require(name and name == path.as_posix() and path != Path(".") and name not in files
                and not path.is_absolute() and ".." not in path.parts and SHA256.fullmatch(digest)
                and member.resolve() == member and member.is_file() and file_hash(member) == digest,
                f"SHA-256 receipt differs for {name}")
        files[name] = digest
    require(files, "Empty SHA-256 receipt")
    return files


def verify_original_campaign(root, seed, receipt):
    index = root / "SHA256SUMS.txt"
    require(index.is_file(), "Original campaign archive receipt is missing")
    files = verify_receipts(root, index, expected_sha256=receipt["campaign_manifest_sha256"])
    backup = Path("backups/M2/Q1", f"seed-{seed}")
    original = Path("production/M2/Q1", f"seed-{seed}")
    require(files.get((backup / "seed.tar.gz").as_posix()) == receipt["original_seed_archive_sha256"]
            and (backup / "verification.json").as_posix() in files,
            "Selected original seed archive is missing or unbound")
    require(files.get((original / "d2-agreement.json").as_posix()) == receipt["original_legacy_proof_sha256"],
            "Original archived D2 proof differs")
    require((original / "recovery.json").as_posix() in files
            and (original / "results/experiments.parquet").as_posix() in files,
            "Original run evidence is incomplete")
    return verify_backup(root / backup)


def verify_supplemental(directory, campaign, median, archived, parity_path, provenance, simulator, ids,
                        manifest, source_sha256, *, trusted_receipt_sha256=SUPPLEMENTAL_RECEIPT_SHA256):
    """Verify the registered proof without replacing any member of the campaign."""
    directory = Path(directory).resolve()
    expected = EVIDENCE_FILES | {"receipt.json"}
    require(directory.is_dir() and {path.name for path in directory.iterdir()} == expected,
            "Supplemental evidence must contain exactly one proof and its required receipts")
    require(all((directory / name).resolve() == directory / name for name in expected),
            "Supplemental evidence files must be local to the receipt")
    receipt = read_attested_json(directory / "receipt.json", trusted_receipt_sha256)
    require(receipt["format"] == "tinyfault-m2-supplemental-d2-v1" and receipt["files"].keys() == EVIDENCE_FILES,
            "Incompatible supplemental evidence format")
    proof, validation, inputs = (
        read_attested_json(directory / name, receipt["files"][name])
        for name in ("proof.json", "validation.json", "validation-inputs.json")
    )
    parity = read_attested_json(parity_path, receipt["d3_parity_sha256"])
    seed = median["seed"]
    require(validation["seed"] == seed == provenance["seed"] and validation["profile"] == "Q1"
            and archived["model"] == parity["model"] == median["model_id"] == "M2",
            "Supplemental proof model or seed differs")
    require(provenance["run_id"] == median["run_id"] and provenance["epoch"] == median["best_epoch"],
            "Supplemental proof checkpoint identity differs")
    require(all(record["split_sha256"] == manifest["split_sha256"] == provenance["split_sha256"]
                for record in (inputs, archived, proof["provenance"], validation["checkpoint_provenance"],
                               parity["provenance"])), "Supplemental split fingerprint differs")
    require(all(record["preprocess_sha256"] == manifest["preprocess_sha256"] == provenance["preprocess_sha256"]
                for record in (inputs, archived, proof["provenance"], validation["checkpoint_provenance"],
                               parity["provenance"])), "Supplemental preprocessing fingerprint differs")
    require(proof["provenance"] == validation["checkpoint_provenance"] == archived["provenance"]
            == parity["provenance"] == provenance, "Supplemental proof checkpoint identity differs")
    require(receipt["quantizer_version"] == archived["quantizer_version"] == simulator.quantizer_version
            == QUANTIZATION_VERSION and receipt["simulator_version"] == archived["simulator_version"]
            == SIMULATOR_VERSION, "Incompatible quantizer or simulator version")
    require(all(record["quantization_sha256"] == simulator.quantization_sha256
                for record in (proof, validation, archived, parity)), "Supplemental integer representation differs")
    require(proof["scope"] == "supplemental_shared_validation" and proof["archive_evidence_retained"] is True
            and proof["validation_only"] is True and proof["source"]["source_sha256"] == source_sha256,
            "Stale or incompatible supplemental validation source")
    require(archived["split"] == "validation" and archived["metric"] == "accuracy"
            and len(ids) == len(set(ids)) == archived["samples"] == proof["samples"]
            == validation["samples"] == VALIDATION_SAMPLES and ids == manifest["splits"]["validation"]
            and inputs["validation_ids_sha256"] == fingerprint(ids)
            and inputs["shape"] == [VALIDATION_SAMPLES, *simulator.input_shape]
            and inputs["counts"] == manifest["class_counts"]["validation"]
            and inputs["materialized_splits"] == ["validation"]
            and validation["held_out_evaluations"] == inputs["optimizer_updates"] == 0,
            "Incomplete full-validation records")
    require(SHA256.fullmatch(inputs["features_sha256"])
            and inputs["features_sha256"] == validation["features_sha256"] == parity["feature_sha256"],
            "Supplemental validation inputs differ from D3")
    tensors = validation["intermediate_tensor_sha256"]
    require(tensors.keys() == simulator.domains.keys() and all(SHA256.fullmatch(value) for value in tensors.values()),
            "Missing or invalid full-validation tensor records")
    agreement, delta = proof["prediction_agreement"], proof["absolute_metric_difference"]
    require(proof["meets_d2"] is True and type(agreement) in (int, float) and type(delta) in (int, float)
            and math.isfinite(agreement) and math.isfinite(delta)
            and 0.999 <= agreement <= 1 and 0 <= delta <= 0.001
            and agreement == validation["prediction_agreement"] and delta == validation["accuracy_delta"]
            and proof["integer_metric"] == validation["integer_accuracy"] == archived["integer_metric"]
            == median["validation_metric"], "Supplemental validation fails frozen D2 agreement")
    backup = verify_original_campaign(campaign, seed, receipt)
    best = f"checkpoints/{provenance['run_id']}/best.pt"
    require(backup["seed"] == seed and backup["run_id"] == median["run_id"]
            and backup["files"][best]["sha256"] == provenance["qat_checkpoint_sha256"]
            and backup["files"]["d2-agreement.json"]["sha256"] == receipt["original_legacy_proof_sha256"],
            "Original seed archive does not belong to the selected checkpoint")
    recovery = read_attested_json(campaign / "production/M2/Q1" / f"seed-{seed}" / "recovery.json",
                                  backup["files"]["recovery.json"]["sha256"])
    require(recovery["run_id"] == median["run_id"] and recovery["paused_at_step"] == 15
            and recovery["restored_step_plus_one"] == 16 and SHA256.fullmatch(recovery["sha256"]),
            "Original fresh-process recovery evidence differs")
    return {"mode": "supplemental", "receipt_sha256": trusted_receipt_sha256,
            "campaign_manifest_sha256": receipt["campaign_manifest_sha256"],
            "original_seed_archive_sha256": backup["archive_sha256"],
            "original_legacy_proof_sha256": receipt["original_legacy_proof_sha256"],
            "checkpoint_sha256": provenance["qat_checkpoint_sha256"], "samples": VALIDATION_SAMPLES,
            "integer_metric": proof["integer_metric"], "prediction_agreement": agreement,
            "absolute_metric_difference": delta, "fresh_process_recovery": recovery}
