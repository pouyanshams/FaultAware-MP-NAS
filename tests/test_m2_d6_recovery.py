"""Subprocess recovery and provenance tests for the D6 orchestration on CPU fixtures."""

import copy
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

import torch
from torch import nn
from torch.utils.data import TensorDataset
import yaml

from common import ROOT, config

sys.path.insert(0, str(ROOT / "scripts"))
from local_campaign import backup_seed
import m2_d6_dataset as data
import m2_d6_evidence as proof
import m2_fault_smoke as runner
from m2_d6_ledger import campaign_lock, verify_archive
from tinyfault.config import config_hash, load_config
from tinyfault.datasets.common import DatasetBundle, file_hash, fingerprint
from tinyfault.faults import Trial
from tinyfault.integer import IntegerSimulator
from tinyfault.qat.config import resolve_qat_config
from tinyfault.qat.model import QATModel
from tinyfault.utils.precision import configure_fp32


CRASH_STAGES = ("before_injection", "after_injection", "during_inference", "before_result_commit", "during_backup")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def load(path):
    return json.loads(path.read_text())


def write_receipt(directory):
    entries = sorted(path for path in directory.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt")
    (directory / "SHA256SUMS.txt").write_text("".join(
        f"{file_hash(path)}  {path.relative_to(directory).as_posix()}\n" for path in entries))


def synthetic_setup(base, cfg, simulator, ids):
    raw = base / "raw/speech_commands_v0.02"
    training, validation, test = ["yes/train.wav"], ids, ["right/test.wav"]
    files = [*training, *validation, *test, "_background_noise_/exercise_bike.wav"]
    for name in files:
        path = raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 8, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x00" * 8)
    lists = ("validation_list.txt", "testing_list.txt")
    for file, samples in zip(lists, (validation, test), strict=True):
        (raw / file).write_text("\n".join(samples) + "\n")
    directory = base / "frozen-campaign"
    run = directory / "production/M2/Q1/seed-1"
    run_id = "M2-synthetic-seed-1"
    best = run / "checkpoints" / run_id / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"synthetic-only trusted fixture")
    split = {"train": training, "validation": validation, "test": test}
    counts = {"validation": [len(ids)] + [0] * 11}
    manifest = {
        "splits": split, "class_counts": counts,
        "details": {"official_speech_counts": {key: len(value) for key, value in split.items()},
                    "background_files": {"validation": ["_background_noise_/exercise_bike.wav"]},
                    "silence": {key: {} for key in split}},
        "raw_inventory": [{"path": name, "sha256": file_hash(raw / name)} for name in files + list(lists)],
        "split_sha256": fingerprint(split), "preprocess_sha256": fingerprint(cfg["dataset"]["preprocessing"]),
    }
    provenance = {
        "qat_checkpoint_sha256": file_hash(best), "seed": 1, "epoch": 10, "run_id": run_id,
        "config_sha256": config_hash(cfg), **{key: manifest[key] for key in ("split_sha256", "preprocess_sha256")},
    }
    receipt_dir = base / "supplement"
    parity_dir = base / "parity"
    archive = {
        **{key: manifest[key] for key in ("split_sha256", "preprocess_sha256")},
        "samples": len(ids), "model": "M2", "split": "validation", "metric": "accuracy", "integer_metric": 1.0,
        "quantizer_version": 1, "simulator_version": 1, "provenance": provenance,
        "meets_d2": False, "quantization_sha256": simulator.quantization_sha256,
    }
    write(run / "recovery.json", {"run_id": run_id, "paused_at_step": 15, "restored_step_plus_one": 16, "sha256": "d" * 64})
    write(run / "d2-agreement.json", archive)
    write(run / "results/experiments.parquet", {"fixture": True})
    backup = directory / "backups/M2/Q1/seed-1"
    backup_seed(run, backup, 1, {"run_id": run_id}, [p for p in run.rglob("*") if p.is_file()])
    write_receipt(directory)
    source, features, selection = "a" * 64, "b" * 64, "c" * 64
    parity = {"model": "M2", "scope": "median_production_q1", "bit_identical": True, "selected_units": 1000,
              "selection_sha256": selection, "provenance": provenance, "quantization_sha256": simulator.quantization_sha256,
              "feature_sha256": features}
    write(parity_dir / "parity.json", parity)
    write_receipt(parity_dir)
    write(receipt_dir / "proof.json", {
        "samples": len(ids), "prediction_agreement": 1.0, "absolute_metric_difference": 0.0, "meets_d2": True,
        "integer_metric": 1.0, "validation_only": True, "archive_evidence_retained": True,
        "scope": "supplemental_shared_validation", "source": {"source_sha256": source}, "provenance": provenance,
        "quantization_sha256": simulator.quantization_sha256})
    write(receipt_dir / "validation.json", {
        "profile": "Q1", "seed": 1, "checkpoint_provenance": provenance, "features_sha256": features, "samples": len(ids),
        "intermediate_tensor_sha256": {site: "e" * 64 for site in simulator.domains},
        "held_out_evaluations": 0, "prediction_agreement": 1.0, "accuracy_delta": 0.0, "integer_accuracy": 1.0,
        "quantization_sha256": simulator.quantization_sha256})
    write(receipt_dir / "validation-inputs.json", {
        **{key: manifest[key] for key in ("split_sha256", "preprocess_sha256")}, "validation_ids_sha256": fingerprint(ids),
        "features_sha256": features, "shape": [len(ids), *simulator.input_shape],
        "counts": counts["validation"], "optimizer_updates": 0, "materialized_splits": ["validation"]})
    write(receipt_dir / "receipt.json", {
        "format": "tinyfault-m2-supplemental-d2-v1", "files": {name: file_hash(receipt_dir / name) for name in proof.EVIDENCE_FILES},
        "campaign_manifest_sha256": file_hash(directory / "SHA256SUMS.txt"),
        "original_seed_archive_sha256": file_hash(backup / "seed.tar.gz"),
        "original_legacy_proof_sha256": file_hash(run / "d2-agreement.json"),
        "d3_parity_sha256": file_hash(parity_dir / "parity.json"), "quantizer_version": 1, "simulator_version": 1})
    write(base / "fixture.json", {
        "manifest": manifest, "provenance": provenance, "selection": selection, "source": source})
    return load(base / "fixture.json")


def worker(base, stage, resume, destination):
    configure_fp32()
    torch.set_num_threads(1)
    torch.manual_seed(771)
    # Small deterministic CPU graph with enough sites to exercise natural
    # FM2 draws and checked FM3 rejections under the original 60 trial IDs.
    shape = (1, 49, 10)
    model = QATModel(nn.Sequential(nn.Flatten(), nn.Linear(490, 128), nn.ReLU(), nn.Linear(128, 12)), 8, 8)
    features = torch.randn(6, *shape)
    with torch.no_grad():
        model(features)
    model.eval()
    simulator = IntegerSimulator(model, shape)
    labels = simulator.run(simulator.encode_input(features)).argmax(1).clone()
    ids = [f"yes/fixture_{i}.wav" for i in range(len(labels))]
    # The real Week 2 configuration uses batch size 100. Override only the
    # fixture DataLoader adapter to get three batches without changing config.
    config_path = base / "fixture.yaml"
    if not config_path.exists():
        cfg = resolve_qat_config({**config("m2_dscnn.yaml"), "qat": {"weight_bits": 8, "activation_bits": 8}})
        config_path.write_text(yaml.safe_dump(cfg))
        synthetic_setup(base, cfg, simulator, ids)
        write(base / "fixture-approval.json", {"approval": "D6-M2-Q1-checked-arithmetic-methodology", "revision": 3, "approved": True,
                                               "authorization_reference": "Synthetic fixture only"})
    fixture = load(base / "fixture.json")
    cfg = load_config(config_path)
    receipt_dir = base / "supplement"
    manifest, provenance, selection, source = (fixture[key] for key in ("manifest", "provenance", "selection", "source"))
    rows = [{**provenance, "best_epoch": 10, "seed": seed, "validation_metric": score, "status": "complete",
             "is_synthetic": False, "environment_id": "synthetic fixture", "source_sha256": source, "model_id": "M2",
             "metadata_json": json.dumps({"best_checkpoint_sha256": provenance["qat_checkpoint_sha256"]})}
            for seed, score in enumerate((.4, 1.0, .7, 1.0, 1.0))]
    argv = ["--config", str(config_path), "--campaign-root", str(base / "frozen-campaign"),
            "--data-root", str(base / "raw"), "--parity", str(base / "parity"),
            "--supplemental-d2", str(receipt_dir), "--output", str(base / destination),
            "--backup-dir", str(base / "backups"), "--production-authorized",
            "--methodology-approval", str(base / "fixture-approval.json")]
    # Use a separate backup parent for the independent uninterrupted run.
    argv[argv.index("--backup-dir") + 1] += "-" + destination
    if resume:
        argv.append("--resume")
    args = runner.parse_args(argv)
    bundle = DatasetBundle({"validation": TensorDataset(features, labels)}, manifest)
    real_loader = runner.DataLoader

    def stop(label, _):
        if label == stage:
            os._exit(71)

    def fixture_verifier(*args):
        return proof.verify_supplemental(*args, trusted_receipt_sha256=file_hash(receipt_dir / "receipt.json"))

    with (patch.object(runner, "completed_rows", return_value=rows),
          patch.object(runner, "build_frozen_bundle", return_value=bundle),
          patch.object(runner, "frozen_selection", return_value=(ids, [], selection)),
          patch.object(runner, "load_validation_checkpoint", return_value=(model, provenance)),
          patch.object(runner, "VALIDATION_SAMPLES", len(ids)),
          patch.object(proof, "VALIDATION_SAMPLES", len(ids)),
          patch.object(runner, "code_info", return_value={"source_sha256": source}),
          patch.object(runner, "verify_supplemental", side_effect=fixture_verifier),
          patch.object(runner, "DataLoader", side_effect=lambda ds, **kw: real_loader(ds, batch_size=2, shuffle=kw["shuffle"]))):
        return runner.execute(args, hook=stop)


class D6RecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def run_worker(self, stage="", resume=False, destination="campaign"):
        start = time.perf_counter()
        result = subprocess.run([sys.executable, __file__, "fixture-worker", str(self.root), stage,
                                 str(int(resume)), destination], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertIn(result.returncode, (0, 1, 71), result.stderr)
        self.assertFalse("Traceback" in result.stderr, result.stderr)
        return result, time.perf_counter() - start

    def test_real_process_termination_at_five_points_and_exact_replay(self):
        measurements = []
        ledger = self.root / "campaign/ledger.sqlite3"
        for stage in CRASH_STAGES:
            process, elapsed = self.run_worker(stage, resume=bool(measurements))
            self.assertEqual(process.returncode, 71, process.stderr)
            with sqlite3.connect(ledger) as db:
                completed = db.execute("SELECT count(*) FROM batches").fetchone()[0]
                phases = db.execute("SELECT phase FROM phases ORDER BY attempt DESC,timestamp DESC LIMIT 1").fetchone()
                attempts = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
                observed = db.execute("SELECT count(*) FROM applications").fetchone()[0]
            measurements.append({"stage": stage, "subprocess_seconds": elapsed, "terminal_batches": completed,
                                 "attempts": attempts, "applied_records": observed, "latest_phase": phases[0] if phases else None})
        self.assertEqual(measurements[0]["terminal_batches"], 0)
        self.assertEqual(measurements[0]["applied_records"], 0)
        self.assertGreater(measurements[1]["applied_records"], 0)
        self.assertEqual(measurements[3]["latest_phase"], "inference_finished")
        self.assertEqual(measurements[4]["terminal_batches"], 180)
        self.assertTrue(list((self.root / "backups-campaign").glob("*/.campaign.tar.gz.part")))
        process, elapsed = self.run_worker(resume=True)
        self.assertEqual(process.returncode, 1, "synthetic checked failures remain visible")
        self.assertFalse(process.stdout, "backup-only recovery must not repeat trials")
        reconciliation = load(ledger.parent / "reconciliation.json")
        self.assertEqual(reconciliation["interrupted_attempts"], 4)
        self.assertGreater(reconciliation["recovered_batches"], 0)
        self.assertEqual(reconciliation["terminal_batches"], 180)
        self.assertEqual(sum(reconciliation["outcomes"].values()), 360)
        self.assertGreater(reconciliation["outcomes"]["checked_arithmetic_rejection"], 0)
        self.assertGreater(reconciliation["outcomes"]["batch_aborted"], 0)
        self.assertEqual(reconciliation["trial_ids"], sorted(t.digest.hex() for t in runner.frozen_trials(1)))
        frozen_reference = ROOT / "results/week2-d6-preflight/trial-identities.json"
        if frozen_reference.is_file():
            self.assertEqual(set(reconciliation["trial_ids"]), {row["trial_sha256"] for row in load(frozen_reference)["trials"]})

        reply, baseline_time = self.run_worker(destination="uninterrupted")
        self.assertEqual(reply.returncode, 1)
        uninterrupted = self.root / "uninterrupted/ledger.sqlite3"
        comparisons = {
            "planned_injections": "SELECT * FROM injections ORDER BY id",
            "terminal_outcomes": """SELECT a.trial,a.batch,o.sample,o.status,o.target,o.prediction,o.clean_prediction,o.output_sha256
                FROM outcomes o JOIN attempts a ON o.attempt=a.id ORDER BY a.trial,a.batch,o.sample""",
            "terminal_applications": """SELECT b.trial,b.batch,e.injection,e.clean,e.altered FROM applications e
                JOIN batches b ON e.attempt=b.attempt ORDER BY b.trial,b.batch,e.injection""",
        }
        with sqlite3.connect(ledger) as left, sqlite3.connect(uninterrupted) as right:
            for name, query in comparisons.items():
                with self.subTest(comparison=name):
                    self.assertEqual(left.execute(query).fetchall(), right.execute(query).fetchall())
            # A durable stream receipt reconstructs its exact initial PCG64 state.
            row = left.execute("SELECT s.trial, s.sample, s.tensor, s.initial_state, s.digest, t.mode,t.ber,t.trial_index"
                               " FROM streams s JOIN trials t ON s.trial=t.id LIMIT 1").fetchone()
            trial_id, sample, tensor, state, stream, mode, ber, index = row
            trial = Trial(1, index, mode, ber)
            self.assertEqual(trial_id, trial.digest.hex())
            self.assertEqual(stream, trial.stream_digest(sample, json.loads(tensor), "flip"))
            self.assertEqual(json.loads(state), trial.generator(sample, json.loads(tensor), "flip").bit_generator.state)
            self.assertFalse(left.execute("SELECT 1 FROM outcomes WHERE status!='completed' AND output_sha256 IS NOT NULL").fetchone())
            self.assertTrue(left.execute("SELECT 1 FROM injection_events WHERE clean IS NOT NULL AND rng_draw_index>=0").fetchone())

        report_path = self.root / "analytical-report.json"
        analysis = subprocess.run([sys.executable, str(ROOT / "scripts/m2_d6_report.py"),
                                   "--ledger", str(ledger), "--output", str(report_path)],
                                  capture_output=True, text=True, cwd=self.root, timeout=60)
        self.assertEqual(analysis.returncode, 0, analysis.stderr)
        report = load(report_path)
        self.assertTrue(all(row["finalized"] and row["plan_enumeration_complete"] for row in report["trials"]))
        self.assertEqual(sum(row["correct"] for row in report["conditions"]), 280)
        with sqlite3.connect(ledger) as db:
            candidates = db.execute("SELECT count(*) FROM attempt_outcomes").fetchone()[0]
            self.assertGreater(candidates, sum(reconciliation["outcomes"].values()))

        backup = load(ledger.parent / "backup.json")
        archive = Path(backup["archive"])
        self.assertEqual(file_hash(archive), backup["sha256"])
        receipt = ledger.parent / "SHA256SUMS.txt"
        members = {name: sha for sha, name in (line.split("  ", 1) for line in receipt.read_text().splitlines())}
        verify_archive(archive, {**members, "SHA256SUMS.txt": file_hash(receipt)})
        before = ledger.stat().st_size, file_hash(ledger), file_hash(archive)
        process, _ = self.run_worker(resume=True)
        self.assertEqual(process.returncode, 1)
        self.assertFalse(process.stdout)
        self.assertEqual((ledger.stat().st_size, file_hash(ledger), file_hash(archive)), before)
        if destination := os.getenv("D6_FINAL_FIXTURE_OUTPUT"):
            target = Path(destination)
            target.mkdir()
            shutil.copytree(ledger.parent, target / "campaign", ignore=shutil.ignore_patterns(".writer.lock"))
            shutil.copy2(archive, target / "campaign.tar.gz")
            (target / "campaign.tar.gz.sha256").write_text(f"{backup['sha256']}  campaign.tar.gz\n")
            write(target / "fixture-test-results.json", {
                "scope": "synthetic CPU fixture only", "production_inferences": 0, "production_faults": 0,
                "proof_verified": load(ledger.parent / "provenance.json")["evidence"]["mode"],
                "dataset_read_only_verification": load(ledger.parent / "provenance.json")["raw"]["held_out_wavs_opened"] == 0,
                "intervals": measurements, "backup_resume_seconds": elapsed,
                "uninterrupted_subprocess_seconds": baseline_time, "ledger_bytes": before[0],
                "independent_backup_bytes": archive.stat().st_size, "terminal_replay_comparisons": list(comparisons),
            })

    def test_refuses_unapproved_or_duplicate_output(self):
        args = runner.parse_args(["--config", "missing", "--campaign-root", "missing", "--parity", "missing",
                                  "--data-root", "missing", "--output", "missing"])
        with self.assertRaisesRegex(ValueError, "explicit authorization"):
            runner.execute(args)
        output = self.root / "output"
        with campaign_lock(output, False):
            with self.assertRaises(FileExistsError):
                with campaign_lock(output, False):
                    self.fail("Duplicate directory claimed")
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with campaign_lock(output, True):
                    self.fail("Another writer acquired the lock")

    def test_receipt_rejects_missing_path_substitution_and_official_list_reassignment(self):
        cfg = resolve_qat_config({**config("m2_dscnn.yaml"), "qat": {"weight_bits": 8, "activation_bits": 8}})
        model = QATModel(nn.Sequential(nn.Linear(4, 12)), 8, 8)
        with torch.no_grad():
            model(torch.ones((2, 4)))
        simulator = IntegerSimulator(model.eval(), (4,))
        fixture = synthetic_setup(self.root, cfg, simulator, ["yes/fixture_0.wav"])
        manifest, raw = fixture["manifest"], self.root / "raw/speech_commands_v0.02"
        result = data.verify_raw(cfg, self.root / "raw", manifest)
        self.assertEqual(result["resolved_mount"], str(raw.resolve()))
        self.assertEqual(len(result["verified_raw_files"]), 4)
        self.assertNotIn("right/test.wav", result["verified_raw_files"])
        entry = raw / "yes/fixture_0.wav"
        original = entry.read_bytes()
        entry.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing required D6 raw file"):
            data.verify_raw(cfg, self.root / "raw", manifest)
        entry.write_bytes(original + b"wrong")
        with self.assertRaisesRegex(ValueError, "WAV|SHA-256 differs"):
            data.verify_raw(cfg, self.root / "raw", manifest)
        entry.write_bytes(original)
        bad = copy.deepcopy(manifest)
        (raw / "validation_list.txt").write_text("yes/train.wav\n")
        for item in bad["raw_inventory"]:
            if item["path"] == "validation_list.txt":
                item["sha256"] = file_hash(raw / "validation_list.txt")
        with self.assertRaisesRegex(ValueError, "violates its official split"):
            data.verify_raw(cfg, self.root / "raw", bad)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fixture-worker":
        _, _, fixture_root, stage, resume, output = sys.argv
        raise SystemExit(worker(Path(fixture_root), stage, resume == "1", output))
    unittest.main()
