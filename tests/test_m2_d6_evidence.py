"""CPU-only tests of the D6 readiness path and its immutable proof binding."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from common import ROOT, config
from tinyfault.datasets.common import DatasetBundle, file_hash, fingerprint
from tinyfault.integer import IntegerSimulator
from tinyfault.models import build_model
from tinyfault.qat.config import resolve_qat_config
from tinyfault.qat.model import QATModel
from tinyfault.utils.precision import configure_fp32

sys.path.insert(0, str(ROOT / "scripts"))
from local_campaign import backup_seed
import m2_d6_evidence as evidence
import m2_fault_smoke as runner


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_receipt(directory, receipt):
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p != receipt)
    receipt.write_text("".join(f"{file_hash(p)}  {p.relative_to(directory).as_posix()}\n" for p in files))


class M2D6EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_fp32()
        torch.set_num_threads(1)
        torch.manual_seed(19)
        base = config("m2_dscnn.yaml")
        cls.config = resolve_qat_config({**base, "qat": {"weight_bits": 8, "activation_bits": 8}})
        cls.model = QATModel(build_model(base), 8, 8)
        with torch.no_grad():
            cls.model(torch.randn(2, *base["dataset"]["input_shape"]))
        cls.model.eval()
        cls.simulator = IntegerSimulator(cls.model, base["dataset"]["input_shape"])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.campaign = self.root / "campaign"
        self.bundle_dir = self.root / "supplemental"
        self.production = self.campaign / "production/M2/Q1/seed-1"
        self.backup = self.campaign / "backups/M2/Q1/seed-1"
        self.parity = self.root / "parity/parity.json"
        run = "M2-synthetic-seed-1"
        best = self.production / "checkpoints" / run / "best.pt"
        best.parent.mkdir(parents=True)
        torch.save(self.model.state_dict(), best)
        self.digest = file_hash(best)
        identity = {"split_sha256": "a" * 64, "preprocess_sha256": "b" * 64}
        self.provenance = {**identity, "qat_checkpoint_sha256": self.digest, "seed": 1, "epoch": 10, "run_id": run}
        self.median = {"seed": 1, "run_id": run, "best_epoch": 10, "model_id": "M2", "validation_metric": .75}
        self.ids = [f"synthetic/{i}" for i in range(4445)]
        counts = [375, 375] + [369] * 9 + [374]
        self.manifest = {**identity, "splits": {"validation": self.ids}, "class_counts": {"validation": counts}}
        self.source = "c" * 64
        integer = self.simulator.quantization_sha256
        self.archived = {**identity, "meets_d2": False, "samples": 4445, "model": "M2", "metric": "accuracy",
                         "split": "validation", "integer_metric": .75, "provenance": self.provenance,
                         "quantization_sha256": integer, "quantizer_version": 1, "simulator_version": 1}
        save(self.production / "d2-agreement.json", self.archived)
        save(self.production / "recovery.json", {"run_id": run, "paused_at_step": 15,
                                                "restored_step_plus_one": 16, "sha256": "d" * 64})
        results = self.production / "results"
        results.mkdir()
        (results / "experiments.parquet").write_bytes(b"Fixture; cohort loading is mocked.")
        backup_seed(self.production, self.backup, 1, self.median, sorted(
            path for path in self.production.rglob("*") if path.is_file()))
        archive_manifest = self.campaign / "SHA256SUMS.txt"
        write_receipt(self.campaign, archive_manifest)
        self.selection_hash = "1" * 64
        feature = "e" * 64
        save(self.parity, {"model": "M2", "scope": "median_production_q1", "bit_identical": True,
                           "selected_units": 1000, "selection_sha256": self.selection_hash,
                           "provenance": self.provenance, "quantization_sha256": integer, "feature_sha256": feature})
        write_receipt(self.parity.parent, self.parity.parent / "SHA256SUMS.txt")
        save(self.bundle_dir / "proof.json", {
            "scope": "supplemental_shared_validation", "archive_evidence_retained": True, "validation_only": True,
            "source": {"source_sha256": self.source}, "provenance": self.provenance,
            "quantization_sha256": integer, "samples": 4445, "meets_d2": True,
            "prediction_agreement": 1., "absolute_metric_difference": 0., "integer_metric": .75})
        save(self.bundle_dir / "validation.json", {
            "profile": "Q1", "seed": 1, "checkpoint_provenance": self.provenance,
            "quantization_sha256": integer, "features_sha256": feature, "samples": 4445,
            "intermediate_tensor_sha256": {site: "f" * 64 for site in self.simulator.domains},
            "held_out_evaluations": 0, "prediction_agreement": 1., "accuracy_delta": 0., "integer_accuracy": .75})
        save(self.bundle_dir / "validation-inputs.json", {
            **identity, "validation_ids_sha256": fingerprint(self.ids), "shape": [4445, *self.simulator.input_shape],
            "counts": counts, "materialized_splits": ["validation"], "features_sha256": feature, "optimizer_updates": 0})
        self.receipt = self.bundle_dir / "receipt.json"
        save(self.receipt, {"format": "tinyfault-m2-supplemental-d2-v1",
                            "files": {name: file_hash(self.bundle_dir / name) for name in evidence.EVIDENCE_FILES},
                            "campaign_manifest_sha256": file_hash(archive_manifest),
                            "original_seed_archive_sha256": file_hash(self.backup / "seed.tar.gz"),
                            "original_legacy_proof_sha256": file_hash(self.production / "d2-agreement.json"),
                            "d3_parity_sha256": file_hash(self.parity), "quantizer_version": 1, "simulator_version": 1})

    def verify(self, pin=None):
        return evidence.verify_supplemental(
            self.bundle_dir, self.campaign, self.median, self.archived, self.parity, self.provenance,
            self.simulator, self.ids, self.manifest, self.source,
            trusted_receipt_sha256=pin or file_hash(self.receipt))

    def update(self, name, change):
        path = self.bundle_dir / name
        data = json.loads(path.read_text())
        change(data)
        save(path, data)
        if path != self.receipt:
            receipt = json.loads(self.receipt.read_text())
            receipt["files"][name] = file_hash(path)
            save(self.receipt, receipt)

    def test_valid_proof_preserves_original_archive_and_validates_recovery(self):
        archive = self.backup / "seed.tar.gz"
        before = file_hash(archive)
        result = self.verify()
        self.assertEqual(result["original_seed_archive_sha256"], before)
        self.assertEqual(result["fresh_process_recovery"]["restored_step_plus_one"], 16)
        self.assertEqual(file_hash(archive), before)

    def test_incorrect_checkpoint_identity(self):
        self.update("proof.json", lambda r: r["provenance"].update(qat_checkpoint_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            self.verify()

    def test_incorrect_model_and_seed(self):
        self.archived["model"] = "M3"
        with self.assertRaisesRegex(ValueError, "model or seed"):
            self.verify()
        self.archived["model"] = "M2"
        self.update("validation.json", lambda r: r.update(seed=2))
        with self.assertRaisesRegex(ValueError, "model or seed"):
            self.verify()

    def test_incorrect_split_and_preprocessing(self):
        for name, diagnostic in (("split_sha256", "split fingerprint"), ("preprocess_sha256", "preprocessing fingerprint")):
            with self.subTest(field=name):
                self.update("validation-inputs.json", lambda r: r.update({name: "0" * 64}))
                with self.assertRaisesRegex(ValueError, diagnostic):
                    self.verify()
                self.update("validation-inputs.json", lambda r: r.update({name: self.manifest[name]}))

    def test_missing_validation_record_and_duplicate_proof(self):
        path = self.bundle_dir / "validation.json"
        saved = path.read_bytes()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "required receipts"):
            self.verify()
        path.write_bytes(saved)
        shutil.copyfile(self.bundle_dir / "proof.json", self.bundle_dir / "proof-copy.json")
        with self.assertRaisesRegex(ValueError, "exactly one proof"):
            self.verify()

    def test_incomplete_samples_and_tensor_boundaries(self):
        self.update("validation.json", lambda r: r.update(samples=4444))
        with self.assertRaisesRegex(ValueError, "Incomplete full-validation records"):
            self.verify()
        self.update("validation.json", lambda r: (r.update(samples=4445),
                                                 r["intermediate_tensor_sha256"].pop(next(iter(self.simulator.domains)))))
        with self.assertRaisesRegex(ValueError, "tensor records"):
            self.verify()

    def test_modified_proof_and_attestation(self):
        path = self.bundle_dir / "proof.json"
        original = path.read_bytes()
        pin = file_hash(self.receipt)
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs for proof.json"):
            self.verify(pin)
        path.write_bytes(original)
        self.receipt.write_bytes(self.receipt.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs for receipt.json"):
            self.verify(pin)

    def test_modified_and_missing_original_archive(self):
        archive = self.backup / "seed.tar.gz"
        with archive.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 receipt differs"):
            self.verify()
        archive.unlink()
        with self.assertRaisesRegex(ValueError, "SHA-256 receipt differs"):
            self.verify()

    def test_incompatible_simulator_or_quantizer(self):
        for field in ("simulator_version", "quantizer_version"):
            self.update("receipt.json", lambda r: r.update({field: 2}))
            with self.assertRaisesRegex(ValueError, "quantizer or simulator version"):
                self.verify()
            self.update("receipt.json", lambda r: r.update({field: 1}))

    def test_stale_source_and_unchanged_d2_threshold(self):
        self.update("proof.json", lambda r: r["source"].update(source_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.verify()
        self.update("proof.json", lambda r: (r["source"].update(source_sha256=self.source),
                                            r.update(prediction_agreement=.998)))
        self.update("validation.json", lambda r: r.update(prediction_agreement=.998))
        with self.assertRaisesRegex(ValueError, "frozen D2 agreement"):
            self.verify()

    def run_fixture(self, *, supplemental, already_passed=False):
        d4 = self.root / "d4.sha256"
        fixture = self.root / "d4-source.txt"
        fixture.write_bytes(b"synthetic D4 fixture")
        d4.write_text(f"{file_hash(fixture)}  {fixture.name}\n")
        argv = ["--config", str(self.root / "config.yaml"), "--campaign-root", str(self.campaign),
                "--data-root", str(self.root / "data"), "--parity", str(self.parity.parent), "--output",
                str(self.root / "output"), "--d4-source-receipt", str(d4), "--dry-run"]
        if supplemental:
            argv += ["--supplemental-d2", str(self.bundle_dir)]
        rows = [{**self.median, "seed": seed, "validation_metric": score, "status": "complete", "is_synthetic": False,
                 "environment_id": "fixture", "source_sha256": self.source,
                 "metadata_json": json.dumps({"best_checkpoint_sha256": self.digest})}
                for seed, score in enumerate((.4, .75, .7, .8, .9))]
        bundle = DatasetBundle({"validation": range(4445)}, self.manifest)
        if already_passed:
            self.archived["meets_d2"] = True
            save(self.production / "d2-agreement.json", self.archived)
        with (patch.object(runner, "ROOT", self.root), patch.object(runner, "verify_sources"),
              patch.object(runner, "D4_SOURCE_RECEIPT_SHA256", file_hash(d4)),
              patch.object(runner, "load_config", return_value=self.config),
              patch.object(runner, "completed_rows", return_value=rows),
              patch.object(runner, "build_frozen_bundle", return_value=bundle),
              patch.object(runner, "load_validation_checkpoint", return_value=(self.model, self.provenance)),
              patch.object(runner, "frozen_selection", return_value=(self.ids, [], self.selection_hash)),
              patch.object(runner, "code_info", return_value={"source_sha256": self.source}),
              patch.object(runner, "verify_supplemental", side_effect=lambda *args:
                           evidence.verify_supplemental(*args, trusted_receipt_sha256=file_hash(self.receipt))),
              patch.object(runner, "fault_trials", side_effect=AssertionError("dry run attempted trials")),
              patch.object(runner, "compare_validation", side_effect=AssertionError("dry run attempted inference")),
              patch.object(IntegerSimulator, "run", side_effect=AssertionError("dry run attempted integer inference"))):
            return runner.execute(runner.parse_args(argv))

    def test_synthetic_dry_run_initializes_without_inference_or_trials(self):
        self.assertEqual(self.run_fixture(supplemental=True), 0)
        output = self.root / "output"
        self.assertEqual({p.name for p in output.iterdir()}, {"readiness.json", "SHA256SUMS.txt"})
        self.assertEqual(set(evidence.verify_receipts(output, output / "SHA256SUMS.txt")), {"readiness.json"})
        data = json.loads((output / "readiness.json").read_text())
        self.assertEqual((data["status"], data["inferences_executed"], data["fault_trials_executed"]),
                         ("readiness_only", 0, 0))
        self.assertEqual(data["trial_configuration"]["verified_identities"], 60)
        self.assertEqual(data["evidence"]["fresh_process_recovery"]["restored_step_plus_one"], 16)
        if target := os.environ.get("D6_SYNTHETIC_FIXTURE_OUTPUT"):
            shutil.copytree(output, Path(target))

    def test_archived_proof_backward_compatibility_and_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate valid D2 proof"):
            self.run_fixture(supplemental=True, already_passed=True)
        self.assertFalse((self.root / "output").exists())
        self.assertEqual(self.run_fixture(supplemental=False, already_passed=True), 0)
        data = json.loads((self.root / "output/readiness.json").read_text())
        self.assertEqual(data["evidence"]["mode"], "archived")

    def test_invalid_archived_proof_without_supplement_creates_no_output(self):
        with self.assertRaisesRegex(ValueError, "lacks verified full D2"):
            self.run_fixture(supplemental=False)
        self.assertFalse((self.root / "output").exists())

    def test_duplicate_cli_arguments_and_output_inside_archive_are_rejected(self):
        args = ["--config", "config.yaml", "--campaign-root", str(self.campaign), "--data-root", "data",
                "--parity", str(self.parity.parent), "--output", str(self.campaign / "new-output"), "--dry-run"]
        with self.assertRaisesRegex(ValueError, "output must be separate"):
            runner.execute(runner.parse_args(args))
        with self.assertRaises(SystemExit) as exc:
            runner.parse_args(args + ["--supplemental-d2", str(self.bundle_dir)] * 2)
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse((self.campaign / "new-output").exists())
