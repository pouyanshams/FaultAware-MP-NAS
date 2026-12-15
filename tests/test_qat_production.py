"""Production QAT integration, held-out isolation, and restart regressions."""

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from common import ROOT, assert_nested_equal, config
from tinyfault.datasets.common import DatasetBundle, fingerprint
from tinyfault.datasets.frozen import _Splits, _cifar, _har, _mitbih, _speech, _toycar
from tinyfault.evaluation.once import evaluate_test_once
from tinyfault.integer.validation import evaluate_validation
from tinyfault.models import build_model
from tinyfault.qat.config import resolve_qat_config
from tinyfault.qat.model import QATModel
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.engine import TrainingSession
from tinyfault.training.qat_evaluation import attach_integer_evaluation
from tinyfault.training.smoke import integer_smoke_components
from tinyfault.utils.seeds import capture_rng


MODELS = ("m1_resnet8.yaml", "m2_dscnn.yaml", "m3_autoencoder.yaml", "m4_har_cnn.yaml", "m5_mitbih_cnn.yaml")


def recipe(name=MODELS[0], bits=8):
    return resolve_qat_config({**config(name), "qat": {"weight_bits": bits, "activation_bits": 8}})


class QATProductionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def session(self, root, *, resume=None, callback=None):
        cfg = recipe()
        components = integer_smoke_components(cfg, 0)
        evaluate = components.integer_evaluate
        if callback is not None:
            components.integer_evaluate = lambda model, split: callback(evaluate, model, split)
        return TrainingSession(cfg, components, repo_root=ROOT, output_root=root, seed=0,
                               resume=resume, is_synthetic=True)

    def test_full_d2_scoring_for_both_profiles_and_all_architectures(self):
        class Clips(TensorDataset):
            machine_ids = np.repeat(["01", "02", "03", "04"], 2)
            labels = np.tile([0, 1], 4)

        generator = torch.Generator().manual_seed(5)
        for name in MODELS:
            for bits in (8, 4):
                with self.subTest(name=name, bits=bits):
                    cfg = recipe(name, bits)
                    features = torch.randn(8, *cfg["dataset"]["input_shape"], generator=generator)
                    model = QATModel(build_model(config(name)), **cfg["qat"])
                    with torch.no_grad():
                        model(features)
                    model.eval()
                    if cfg["model"]["id"] == "M3":
                        ds = Clips(torch.stack((features, features / 2), dim=1), torch.tensor(Clips.labels))
                    else:
                        ds = TensorDataset(features, torch.arange(8) % cfg["model"]["output_features"])
                    ids = {s: [f"{s}/{i}" for i in range(len(ds))] for s in ("validation", "test")}
                    bundle = DatasetBundle({"validation": ds, "test": ds},
                                           {"splits": ids, "split_sha256": fingerprint(ids), "preprocess_sha256": "fixture"})
                    component = attach_integer_evaluation(SimpleNamespace(), cfg, bundle)
                    expected = evaluate_validation(cfg, bundle, model, compare=False)
                    self.assertEqual(expected["samples"], len(ds))
                    for split in ids:
                        self.assertEqual(component.integer_evaluate(model, split), expected["integer_metric"])

    def test_integer_evaluation_isolates_training_model_and_rng(self):
        def callback(evaluate, snapshot, split):
            self.assertFalse(snapshot.training)
            self.assertEqual(next(snapshot.parameters()).device.type, "cpu")
            random.random()
            np.random.rand()
            torch.rand(())
            with torch.no_grad():
                next(snapshot.parameters()).zero_()
            return .2

        with tempfile.TemporaryDirectory() as directory:
            session = self.session(directory, callback=callback)
            before = {k: v.clone() for k, v in session.model.state_dict().items() if isinstance(v, torch.Tensor)}
            rng = capture_rng("cpu")
            self.assertEqual(session._evaluate("validation"), .2)
            self.assertTrue(session.model.training)
            self.assertTrue(all(torch.equal(data, session.model.state_dict()[key]) for key, data in before.items()))
            assert_nested_equal(self, capture_rng("cpu"), rng)
            with self.assertRaisesRegex(ValueError, "once-only ledger"):
                session._evaluate("test")

    def test_earliest_integer_best_and_completed_ledger_recovery(self):
        events = []
        with tempfile.TemporaryDirectory() as directory:
            def callback(evaluate, snapshot, split):
                events.append((split, int(snapshot.clipping_epoch)))
                if split == "validation":
                    evaluate(snapshot, split)
                    return 0.75
                self.assertEqual(int(snapshot.clipping_epoch), 1)
                self.assertEqual(session.state["epoch"], 2)
                self.assertEqual(session.state["best_epoch"], 1)
                self.assertEqual(json.loads(session.test_ledger_path.read_text())["status"], "started")
                return evaluate(snapshot, split)

            session = self.session(directory, callback=callback)
            original_save = session._save

            def crash_after_test(path):
                if session.state["status"] == "complete":
                    raise OSError("failure after committing test ledger")
                return original_save(path)

            with patch.object(session, "_save", side_effect=crash_after_test):
                with self.assertRaisesRegex(OSError, "after committing test ledger"):
                    session.run(install_signal_handlers=False)
            self.assertEqual(events, [("validation", 1), ("validation", 2), ("test", 1)])
            ledger = json.loads(session.test_ledger_path.read_text())
            sha = hashlib.sha256(session.best_path.read_bytes()).hexdigest()
            self.assertEqual(ledger["identity"]["checkpoint_sha256"], sha)
            self.assertEqual(ledger["identity"]["test_split_sha256"], session.components.test_split_sha256)

            def forbid(*args):
                self.fail("Resuming a committed test ledger must not evaluate any split")

            resumed = self.session(directory, resume=session.last_path, callback=forbid)
            row = resumed.run(install_signal_handlers=False)
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["best_epoch"], 1)
            self.assertEqual(row["test_metric"], ledger["metric"])
            self.assertEqual(json.loads(row["metadata_json"])["best_checkpoint_sha256"], sha)
            self.assertEqual(resumed.run(install_signal_handlers=False), row)
            with self.assertRaisesRegex(RuntimeError, "Duplicate test evaluation"):
                evaluate_test_once(session.test_ledger_path, ledger["identity"], forbid, reuse_completed=False)
            session.best_path.write_bytes(b"substituted checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resumed.run(install_signal_handlers=False)

    def test_ambiguous_final_test_is_never_repeated(self):
        with tempfile.TemporaryDirectory() as directory:
            seen = []

            def callback(evaluate, snapshot, split):
                if split == "test":
                    seen.append(split)
                    raise OSError("interrupted test pass")
                return evaluate(snapshot, split)

            active = self.session(directory, callback=callback)
            with self.assertRaisesRegex(OSError, "interrupted test pass"):
                active.run(install_signal_handlers=False)
            self.assertEqual(json.loads(active.test_ledger_path.read_text())["status"], "started")
            resumed = self.session(directory, resume=active.last_path, callback=callback)
            with self.assertRaisesRegex(RuntimeError, "automatic re-evaluation is prohibited"):
                resumed.run(install_signal_handlers=False)
            self.assertEqual(seen, ["test"])

    def test_resume_publishes_committed_pending_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            def callback(evaluate, snapshot, split):
                return 0.5 if split == "validation" else evaluate(snapshot, split)

            session = self.session(directory, callback=callback)
            publish = session._publish_integer_best

            def fail_after_commit():
                if session.pending_best_path.exists():
                    raise OSError("interruption before best publication")
                publish()

            with patch.object(session, "_publish_integer_best", side_effect=fail_after_commit):
                with self.assertRaisesRegex(OSError, "before best publication"):
                    session.run(install_signal_handlers=False)
            saved = load_checkpoint(session.last_path)
            self.assertTrue(session.pending_best_path.exists())
            self.assertFalse(session.best_path.exists())
            self.assertEqual(saved["state"]["epoch"], 1)
            resumed = self.session(directory, resume=session.last_path, callback=callback)
            self.assertEqual(resumed.run(install_signal_handlers=False)["best_epoch"], 1)
            self.assertFalse(resumed.pending_best_path.exists())
            self.assertEqual(hashlib.sha256(resumed.best_path.read_bytes()).hexdigest(),
                             saved["state"]["best_checkpoint_sha256"])

    def test_fresh_process_integer_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "q2.yaml"
            path.write_text(f"extends: {ROOT / 'configs' / MODELS[0]}\nqat:\n  weight_bits: 4\n  activation_bits: 8\n")
            command = [sys.executable, "-B", str(ROOT / "train.py"), "--config", str(path),
                       "--seed", "0", "--device", "cpu", "--smoke-test", "--qat-integer-smoke"]

            def run(name, *flags):
                proc = subprocess.run([*command, "--output-root", str(root / name), *flags],
                                      cwd=ROOT, capture_output=True, text=True, timeout=45,
                                      env={**os.environ, "OMP_NUM_THREADS": "1"})
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            full = run("whole")
            part = run("restarted", "--stop-after-steps", "1")
            self.assertEqual(full["status"], "complete")
            self.assertEqual(part["status"], "paused")
            self.assertFalse((Path(part["checkpoint"]).parent / "test_evaluation.json").exists())
            restarted = run("restarted", "--resume", part["checkpoint"])
            self.assertEqual(restarted["status"], "complete")
            self.assertEqual(run("restarted", "--resume", restarted["checkpoint"]), restarted)
            a, b = [load_checkpoint(x["checkpoint"]) for x in (full, restarted)]
            for key in ("model", "optimizer", "scheduler", "sampler", "rng", "loader_rng"):
                assert_nested_equal(self, a[key], b[key])
            for key in ("epoch", "global_step", "best_epoch", "best_metric", "test_metric"):
                self.assertEqual(a["state"][key], b["state"][key])
            a, b = [load_checkpoint(Path(x["checkpoint"]).with_name("best.pt")) for x in (full, restarted)]
            assert_nested_equal(self, a["model"], b["model"])
            logs = [next((root / name / "logs").glob("*/events.jsonl")) for name in ("whole", "restarted")]
            losses = [[r["loss"] for line in f.read_text().splitlines() if (r := json.loads(line))["event"] == "step"]
                      for f in logs]
            self.assertEqual(*losses)


class HeldOutDatasetTests(unittest.TestCase):
    def test_only_requested_raw_splits_are_read(self):
        def fixture(splits, details=None):
            return {"splits": splits, "class_counts": {s: [len(ids)] for s, ids in splits.items()},
                    "details": details or {}, "raw_inventory": []}

        def check(adapter, module, cfg, manifest, held_out):
            requested = []

            def verify_files(root, _):
                def verify(name):
                    requested.append(name)
                    return root / name
                return verify

            with patch("tinyfault.datasets.frozen._verify_files", side_effect=verify_files):
                splits = _Splits(adapter(module, Path("/fixture"), cfg, manifest, None))
                for name in ("train", "validation", "train"):
                    self.assertGreater(len(splits[name]), 0)
                self.assertTrue(requested)
                self.assertFalse(any(held_out(f) for f in requested), requested)
                self.assertGreater(len(splits["test"]), 0)
                self.assertTrue(any(held_out(f) for f in requested), requested)

        x = np.zeros((2, 1), dtype=np.float32)
        y = np.zeros(2, dtype=np.int64)
        check(_cifar, SimpleNamespace(read_batch=lambda _: (x, y)), {},
              fixture({"train": ["train/0"], "validation": ["train/1"], "test": ["test/0"]}, {"normalization": None}),
              lambda name: name == "test_batch")
        module = SimpleNamespace(part_files=lambda root, part: [root / part / "signals.txt"],
                                 read_part=lambda *args: (x, y, np.ones(2, dtype=int)))
        check(_har, module, {}, fixture({"train": ["subject/1/train/0"], "validation": ["subject/1/train/1"],
                                       "test": ["subject/1/test/0"]}, {"normalization": None}),
              lambda name: name.startswith("test/"))
        module = SimpleNamespace(label_map=lambda cfg: {}, filter_coefficients=lambda: None,
                                 read_record=lambda root, record, *_: (x[:1], y[:1], [f"{record}/1"], {}))
        check(_mitbih, module, {"dataset": {}}, fixture({"train": ["100/1"], "validation": ["101/1"], "test": ["103/1"]},
                                                       {"records": {"train": [100], "validation": [101], "test": [103]}}),
              lambda name: name.startswith("103."))
        module = SimpleNamespace(frame_cache_paths=lambda *args: None, Clips=lambda root, ids, *args, **kw: ids)
        splits = {"train": ["train/normal_id_01_1.wav"], "validation": ["test/normal_id_01_2.wav"],
                  "test": ["test/normal_id_01_3.wav"]}
        m = fixture(splits, {"clip_window_counts": {}})
        m["class_counts"] = {s: [1, 0] for s in splits}
        check(_toycar, module, {}, m, lambda name: name.endswith("_3.wav"))
        module = SimpleNamespace(find_extracted_root=lambda root, names: root, MFCC=lambda *args: None,
                                 read_audio=lambda *args: None, SpeechCommands=lambda root, samples, *args: samples)
        splits = {"train": ["word/train.wav"], "validation": ["word/validation.wav"], "test": ["word/test.wav"]}
        m = fixture(splits, {"frontend_packages": {}, "silence": {s: {} for s in splits},
                             "background_files": {s: [f"noise/{s}.wav"] for s in splits}})
        m["class_counts"] = {s: [1, 0, 0] for s in splits}
        cfg = {"dataset": {"split": dict(validation_list="val.txt", test_list="test.txt"),
                           "classes": ["word", "unknown", "silence"],
                           "preprocessing": dict(mfcc={}, sample_rate=16000, clip_samples=16000)}}
        check(_speech, module, cfg, m, lambda name: name.endswith("test.wav"))
